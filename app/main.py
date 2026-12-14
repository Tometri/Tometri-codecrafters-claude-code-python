import argparse
import json
import os
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

from openai import OpenAI

# Supplied by the challenge at app/lsp_client.py, next to this file.
# The fallback path insert matters: depending on how the program is
# launched, this file's directory may not be on sys.path, and a silent
# import failure would leave the LSP tool unadvertised with no error.
try:
    from lsp_client import LSPClient
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from lsp_client import LSPClient
    except ImportError:
        LSPClient = None

# CodeCrafters sets OPENROUTER_API_KEY and OPENROUTER_BASE_URL when it runs your tests.
# To run your program locally, set OPENROUTER_API_KEY to your own OpenRouter key.
API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# CodeCrafters sets OPENROUTER_MODEL to anthropic/claude-haiku-4.5 when it runs your tests. Locally, you can set it to any model.
MODEL = os.getenv("OPENROUTER_MODEL", default="anthropic/claude-haiku-4.5")

# Safety rails for the loop. A model that keeps requesting tools forever
# would otherwise burn API quota (or hang the tester) with no exit.
MAX_ITERATIONS = 25
BASH_TIMEOUT_SECONDS = 30

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read"
                    }
                },
                "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to write"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                },
                "required": ["file_path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute"
                    }
                },
                "required": ["command"]
            }
        }
    },
]

# Advertised only when skills were discovered: it is the model's way to
# ask for a skill body (level 2 disclosure) on its own initiative.
SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "Skill",
        "description": "Load a skill's instructions into the conversation",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the skill to use"
                },
                "args": {
                    "type": "string",
                    "description": "Optional arguments for the skill"
                }
            },
            "required": ["name"]
        }
    }
}

# Advertised only when the LSP client connected. Arguments point at a
# spot in a file (1-based line and character, as in an editor), not a
# bare symbol name, so same-named symbols in different files stay distinct.
LSP_TOOL = {
    "type": "function",
    "function": {
        "name": "LSP",
        "description": "Find where a symbol at a given file position is defined (goToDefinition) or where it is used (findReferences). Input line and character are one-based UTF-16; results are reported with one-based positions too.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["goToDefinition", "findReferences"]
                },
                "filePath": {
                    "type": "string",
                    "description": "Absolute path, or a path relative to the agent's current working directory."
                },
                "line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based line number of the symbol."
                },
                "character": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based character offset in UTF-16 code units (same as character count for ASCII)."
                }
            },
            "required": ["operation", "filePath", "line", "character"]
        }
    }
}


def execute_tool(tool_call, skills=(), client=None, lsp_client=None):
    """Run one tool call and return its result as a string.

    Failures return an "Error: ..." string instead of raising: the model
    sees what went wrong in the tool result and can recover (fix the path,
    try another command) instead of the whole program crashing.
    """
    try:
        arguments = json.loads(tool_call.function.arguments)
        if tool_call.function.name == "Read":
            with open(arguments["file_path"]) as f:
                return f.read()
        if tool_call.function.name == "Write":
            # Create parent directories if the path has any that don't exist yet.
            directory = os.path.dirname(arguments["file_path"])
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(arguments["file_path"], "w") as f:
                f.write(arguments["content"])
            # The save succeeded; now push the new text to the language
            # server (if connected) before reporting back, so the next
            # lookup answers from the edited code, not the stale copy.
            lsp_sync_write(
                lsp_client, arguments["file_path"], arguments["content"]
            )
            return f"Wrote {len(arguments['content'])} bytes to {arguments['file_path']}"
        if tool_call.function.name == "Bash":
            # shell=True so the command runs exactly as the model wrote it,
            # in this program's working directory. Capture both streams:
            # the model needs stderr to understand failures. The timeout
            # keeps a hung command from hanging the whole agent.
            result = subprocess.run(
                arguments["command"],
                shell=True,
                capture_output=True,
                text=True,
                timeout=BASH_TIMEOUT_SECONDS,
            )
            output = result.stdout + result.stderr
            if output:
                return output
            # Silent success (e.g. rm): tell the model it worked.
            return f"Command completed with exit code {result.returncode}"
        if tool_call.function.name == "Skill":
            # The model chose a skill by matching the request against the
            # advertised descriptions. Return that skill's body — and only
            # that one — as the tool result, with the same folder header
            # a slash invocation gets so relative paths still resolve.
            skill = next(
                (s for s in skills if s["name"] == arguments["name"]), None
            )
            if skill is None:
                available = ", ".join(s["name"] for s in skills) or "none"
                return (
                    f"Error: unknown skill: {arguments['name']}. "
                    f"Available skills: {available}"
                )
            content, _found = substitute_arguments(
                load_skill_body(skill), arguments.get("args", "")
            )
            if skill.get("context") == "fork":
                # The skill asks for a subagent: its body never enters
                # this conversation. Only the answer comes back.
                return run_forked_skill(
                    client, skill, content, skills, lsp_client
                )
            skill_dir = os.path.dirname(skill["path"])
            header = (
                f"Skill: {skill['name']} (located at {skill_dir})\n"
                "Paths in the instructions below are relative to that folder."
            )
            return header + "\n\n" + content
        if tool_call.function.name == "LSP":
            return lsp_lookup(lsp_client, arguments)
        return f"Error: unknown tool: {tool_call.function.name}"
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {BASH_TIMEOUT_SECONDS} seconds"
    except (json.JSONDecodeError, KeyError, OSError, RuntimeError) as e:
        return f"Error: {e}"


# Documents open on the language server this run: URI -> current
# version. Navigation and Write share this state so they always agree
# on which documents are open and which copy is newest. The server
# rejects a second didOpen for the same URI, so each file is opened
# exactly once; later edits go out as didChange with version + 1.
DOCUMENT_VERSIONS = {}


def lsp_document_uri(file_path):
    """Resolve a path (absolute, or relative to the working directory)
    to the absolute file URI the language server knows it by."""
    path = Path(file_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    # as_uri() percent-encodes special characters (spaces and the like).
    return path, path.as_uri()


def lsp_open_document(lsp_client, file_path):
    """Resolve a path to its file URI, opening it with the server first.

    The server needs a document's contents before its first lookup.
    The version is recorded only after the notification succeeds.
    """
    path, uri = lsp_document_uri(file_path)
    if uri not in DOCUMENT_VERSIONS:
        lsp_client.notify("textDocument/didOpen", {
            "textDocument": {
                "uri": uri,
                "languageId": lsp_client.extension_to_language.get(
                    path.suffix, ""
                ),
                "version": 1,
                "text": path.read_text(),
            }
        })
        DOCUMENT_VERSIONS[uri] = 1
    return uri


def lsp_sync_write(lsp_client, file_path, content):
    """Synchronize a saved file with the language server.

    The server holds the text from didOpen, not what's on disk, so a
    Write must push the new contents or later lookups answer from
    stale code. Already-open documents get a full-text didChange with
    the next version; a file the server hasn't seen gets didOpen with
    the saved contents. Files outside the client's language mapping
    are not the server's business.
    """
    if lsp_client is None:
        return
    path, uri = lsp_document_uri(file_path)
    language_id = lsp_client.extension_to_language.get(path.suffix)
    if language_id is None:
        return
    if uri in DOCUMENT_VERSIONS:
        version = DOCUMENT_VERSIONS[uri] + 1
        lsp_client.notify("textDocument/didChange", {
            "textDocument": {"uri": uri, "version": version},
            "contentChanges": [{"text": content}],
        })
        # Advance the recorded version only after the notification
        # succeeds, so a failed sync doesn't burn a version number.
        DOCUMENT_VERSIONS[uri] = version
    else:
        lsp_client.notify("textDocument/didOpen", {
            "textDocument": {
                "uri": uri,
                "languageId": language_id,
                "version": 1,
                "text": content,
            }
        })
        DOCUMENT_VERSIONS[uri] = 1


def lsp_location_parts(location):
    """Split an LSP location into (relative path, one-based line, character)."""
    target_uri = location.get("uri") or location.get("targetUri")
    target_range = (
        location.get("range")
        or location.get("targetSelectionRange")
        or location.get("targetRange")
    )
    start = target_range["start"]
    target_path = Path(
        urllib.parse.unquote(urllib.parse.urlparse(target_uri).path)
    )
    relative = os.path.relpath(target_path, Path.cwd())
    return relative, start["line"] + 1, start["character"] + 1


def lsp_lookup(lsp_client, arguments):
    """Run an LSP operation for the model.

    The model's input is one-based (editor-style); LSP positions are
    zero-based. Convert on the way in, and convert returned ranges
    back to one-based on the way out.
    """
    if lsp_client is None:
        return "Error: LSP client is not connected"
    operation = arguments.get("operation")
    if operation not in ("goToDefinition", "findReferences"):
        return f"Error: unsupported LSP operation: {operation}"

    uri = lsp_open_document(lsp_client, arguments["filePath"])
    position = {
        "line": arguments["line"] - 1,
        "character": arguments["character"] - 1,
    }

    if operation == "goToDefinition":
        result = lsp_client.request("textDocument/definition", {
            "textDocument": {"uri": uri},
            "position": position,
        })
        # The server may return one location, a list of them, or none.
        if isinstance(result, list):
            if not result:
                return "No definition found"
            result = result[0]
        if not result:
            return "No definition found"
        relative, line, character = lsp_location_parts(result)
        return f"Defined in {relative}:{line}:{character}"

    # findReferences: includeDeclaration asks for the symbol's own
    # declaration along with its uses.
    result = lsp_client.request("textDocument/references", {
        "textDocument": {"uri": uri},
        "position": position,
        "context": {"includeDeclaration": True},
    })
    if not result:
        return "No references found"

    # Group by file, keeping every location: several references in one
    # file stay separate entries.
    by_file = {}
    for location in result:
        relative, line, character = lsp_location_parts(location)
        by_file.setdefault(relative, []).append((line, character))

    total = sum(len(positions) for positions in by_file.values())
    lines = [
        f"Found {total} references across {len(by_file)} files:"
    ]
    for relative, positions in by_file.items():
        lines.append("")
        lines.append(f"{relative}:")
        for line, character in sorted(positions):
            lines.append(f"  Line {line}:{character}")
    return "\n".join(lines)


# Diagnostics feedback state. The server publishes reports
# asynchronously; the client queues them behind a cursor. "current"
# holds the latest accepted report per file, "shown" what the model
# was last told, so unchanged issues aren't repeated every turn.
DIAGNOSTICS_STATE = {"cursor": 0, "current": {}, "shown": {}}


def poll_diagnostics(lsp_client):
    """Collect new current diagnostics from the server's queue.

    Returns formatted feedback for issues the model hasn't been shown,
    or None when there's nothing new. A report whose version differs
    from the last version sent for that file describes stale contents
    and is ignored; a report with no version is accepted. The latest
    accepted report replaces the previous one for its file, so an
    empty diagnostics array clears earlier issues.
    """
    if lsp_client is None:
        return None
    response = lsp_client.notifications(
        after=DIAGNOSTICS_STATE["cursor"], timeout_ms=0
    )
    # The cursor advances on every read, even empty or unrelated batches.
    DIAGNOSTICS_STATE["cursor"] = response.get(
        "cursor", DIAGNOSTICS_STATE["cursor"]
    )
    for notification in response.get("notifications", []):
        if notification.get("method") != "textDocument/publishDiagnostics":
            continue
        params = notification.get("params", {})
        uri = params.get("uri")
        version = params.get("version")
        if (
            version is not None
            and uri in DOCUMENT_VERSIONS
            and version != DOCUMENT_VERSIONS[uri]
        ):
            continue
        current = {}
        for diagnostic in params.get("diagnostics", []):
            start = diagnostic["range"]["start"]
            key = (start["line"], start["character"], diagnostic["message"])
            current[key] = diagnostic
        DIAGNOSTICS_STATE["current"][uri] = current

    new_by_file = {}
    for uri, current in DIAGNOSTICS_STATE["current"].items():
        shown = DIAGNOSTICS_STATE["shown"].get(uri, set())
        new_keys = [key for key in current if key not in shown]
        if new_keys:
            path = Path(
                urllib.parse.unquote(urllib.parse.urlparse(uri).path)
            )
            relative = os.path.relpath(path, Path.cwd())
            new_by_file[relative] = sorted(new_keys)
        # Whatever the current report holds is now the baseline: an
        # issue that clears and later returns counts as new again.
        DIAGNOSTICS_STATE["shown"][uri] = set(current)

    if not new_by_file:
        return None
    lines = [
        "<new-diagnostics>The following new diagnostic issues were detected:"
    ]
    for relative, keys in new_by_file.items():
        lines.append("")
        lines.append(f"{relative}:")
        for line, character, message in keys:
            lines.append(f"  [Line {line + 1}:{character + 1}] {message}")
    lines.append("</new-diagnostics>")
    return "\n".join(lines)


def inject_diagnostics(messages, feedback):
    """Append diagnostics feedback to the latest tool result, so it
    reaches the model as part of the conversation it already has."""
    for message in reversed(messages):
        if message.get("role") == "tool":
            message["content"] += "\n\n" + feedback
            return
    messages.append({"role": "user", "content": feedback})


def parse_frontmatter(text):
    """Split a SKILL.md into (frontmatter dict, body string).

    Frontmatter is the YAML between the opening and closing --- markers;
    everything after the closing marker is the body. Returns ({}, text)
    when there is no frontmatter.
    """
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    raw_frontmatter, body = parts[1], parts[2]
    try:
        import yaml
        frontmatter = yaml.safe_load(raw_frontmatter) or {}
    except ImportError:
        # PyYAML isn't installed: parse simple "key: value" lines by hand.
        # Enough for name/description; nested YAML would need the real parser.
        frontmatter = {}
        for line in raw_frontmatter.splitlines():
            if ":" in line and not line.startswith((" ", "\t")):
                key, _, value = line.partition(":")
                frontmatter[key.strip()] = value.strip().strip("\"'")
    return frontmatter, body.strip()


def discover_skills():
    """Find skills under .claude/skills/ and read their frontmatter.

    Progressive disclosure, level 1: only name + description are loaded
    now (~100 tokens per skill). Bodies stay on disk until a skill is
    actually invoked.
    """
    skills = []
    skills_dir = os.path.join(".claude", "skills")
    if not os.path.isdir(skills_dir):
        return skills
    for entry in sorted(os.listdir(skills_dir)):
        skill_md = os.path.join(skills_dir, entry, "SKILL.md")
        if not os.path.isfile(skill_md):
            continue
        with open(skill_md) as f:
            frontmatter, _body = parse_frontmatter(f.read())
        skills.append({
            # The standard requires name to match the folder name, so the
            # folder is a safe fallback if frontmatter omits it.
            "name": frontmatter.get("name", entry),
            "description": frontmatter.get("description", ""),
            # "fork" means the skill runs in a subagent with its own
            # conversation instead of loading into the main one.
            "context": str(frontmatter.get("context", "")).strip().lower(),
            "path": skill_md,
        })
    return skills


def load_skill_body(skill):
    """Load a skill's body (level 2 disclosure) at invocation time.

    Bodies stay on disk until the skill is actually invoked — that is
    the whole point of progressive disclosure.
    """
    with open(skill["path"]) as f:
        _frontmatter, body = parse_frontmatter(f.read())
    return body


def substitute_arguments(body, arguments):
    """Replace argument placeholders in a skill body.

    $ARGUMENTS      -> everything after the skill name, as one string
    $ARGUMENTS[n]   -> the nth argument (zero-based)
    $n              -> shorthand for the nth argument

    Arguments split on whitespace; missing ones become empty strings.
    Returns (text, found) where found says whether any placeholder
    was present.
    """
    positional = arguments.split()
    found = False

    def positional_value(index):
        return positional[index] if index < len(positional) else ""

    def replace_bracketed(match):
        nonlocal found
        found = True
        return positional_value(int(match.group(1)))

    def replace_all(match):
        nonlocal found
        found = True
        return arguments

    def replace_positional(match):
        nonlocal found
        found = True
        return positional_value(int(match.group(1)))

    # Order matters: $ARGUMENTS[n] first, or the plain $ARGUMENTS pass
    # would rewrite its prefix and leave "[n]" dangling.
    text = re.sub(r"\$ARGUMENTS\[(\d+)\]", replace_bracketed, body)
    text = re.sub(r"\$ARGUMENTS\b", replace_all, text)
    text = re.sub(r"\$(\d+)", replace_positional, text)
    return text, found


def run_agent(client, messages, tools, skills, lsp_client=None):
    """Run the agent loop over a conversation until a final answer.

    The main conversation and every subagent run this same loop; only
    the messages list (and the tools on offer) differ. Returns the
    final answer text, or None if the iteration cap was hit.
    """
    diagnostics_extensions = 0
    for _ in range(MAX_ITERATIONS):
        # Before each model request, pass along any new diagnostics
        # the language server has published since the last check.
        feedback = poll_diagnostics(lsp_client)
        if feedback:
            inject_diagnostics(messages, feedback)

        chat = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message

        # Record the assistant's response in the history, tool calls and all.
        # model_dump() turns the SDK object back into the plain dict the API expects.
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            # No tools requested: normally the final answer. But if
            # diagnostics arrived after the last check, the model
            # hasn't seen them yet — hand them over and let it react
            # instead of finishing blind. Capped so a server that
            # keeps publishing can't loop the agent forever.
            feedback = poll_diagnostics(lsp_client)
            if feedback and diagnostics_extensions < 2:
                diagnostics_extensions += 1
                inject_diagnostics(messages, feedback)
                continue
            return message.content or ""

        # Execute each requested tool and feed the result back to the model
        # instead of printing it. The tool_call_id links result to request.
        for tool_call in message.tool_calls:
            result = execute_tool(tool_call, skills, client, lsp_client)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    return None


def run_forked_skill(client, skill, body, skills, lsp_client=None):
    """Run a context: fork skill in a subagent and return its answer.

    The subagent's conversation starts empty: it receives the skill's
    body and nothing else — not the question that triggered it, not the
    catalog. It gets the base tools but not the Skill tool, so a forked
    skill can't fork again. Only the answer crosses back.
    """
    subagent_messages = [{"role": "user", "content": body}]
    # Every model request advertises the LSP tool when connected,
    # subagent requests included.
    subagent_tools = TOOLS + ([LSP_TOOL] if lsp_client is not None else [])
    answer = run_agent(
        client, subagent_messages, subagent_tools, skills, lsp_client
    )
    if answer is None:
        return (
            f"Error: skill {skill['name']} ran in a separate context "
            f"but produced no answer within {MAX_ITERATIONS} iterations."
        )
    return (
        f"Skill {skill['name']} ran in a separate context "
        f"and returned: {answer}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. CodeCrafters sets it when you run `codecrafters test` or `codecrafters submit`. To run your program directly, set it to your own OpenRouter key.")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # Connect the supplied LSP client before the first model request and
    # keep it for the whole run. None means unconfigured: the agent then
    # continues with its existing tools and doesn't advertise LSP.
    lsp_client = LSPClient.from_environment() if LSPClient else None
    if lsp_client is not None:
        print("LSP client connected", file=sys.stderr)

    # The conversation history. It persists across loop iterations and grows:
    # system prompt, user prompt, assistant replies, tool results, ...
    messages = []

    # Advertise skills (level 1 disclosure): name + description only,
    # never the bodies. The model picks from this list; the full
    # instructions load only when a skill is invoked.
    skills = discover_skills()
    if skills:
        lines = ["You have access to the following skills:", ""]
        for skill in skills:
            lines.append(f"- {skill['name']}: {skill['description']}")
        lines += [
            "",
            "If a skill matches the user's request, call the Skill tool with its name",
            "and follow the instructions it returns.",
        ]
        messages.append({"role": "system", "content": "\n".join(lines)})

    # The Skill tool is advertised only when there are skills to load;
    # the LSP tool only when the client connected.
    tools = TOOLS + ([SKILL_TOOL] if skills else [])
    if lsp_client is not None:
        tools = tools + [LSP_TOOL]
        # Edits made through Bash never reach the language server, so
        # steer the model to Write whenever LSP lookups are in play.
        messages.insert(0, {
            "role": "system",
            "content": (
                "A language server is connected. Use the Write tool for "
                "all file edits so the server's copy stays in sync; "
                "edits made through Bash would leave its answers stale. "
                "Tool results may carry <new-diagnostics> feedback from "
                "the server, including problems in files you didn't "
                "edit; use it to repair your edits."
            ),
        })

    messages.append({"role": "user", "content": args.p})

    # Skill invocation: a prompt may stack skills at the start —
    # "/apple /grape 4127" loads both bodies, and the trailing text
    # reaches each as $ARGUMENTS. Expansion runs from the start of the
    # prompt: every token that names a skill is expanded, and the first
    # token that doesn't ends the run. That token and everything after
    # it become the argument text for every expanded skill.
    skills_by_name = {s["name"]: s for s in skills}
    tokens = args.p.split()
    invoked = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("/") and token[1:] in skills_by_name:
            skill = skills_by_name[token[1:]]
            if skill.get("context") == "fork" and invoked:
                # A forked skill ends a stacking run: it is never
                # expanded alongside another, so it and everything
                # after it become argument text.
                break
            invoked.append(skill)
            index += 1
            if skill.get("context") == "fork":
                break
        else:
            break
    if invoked:
        arguments = " ".join(tokens[index:])
        # Replace the raw prompt with one user message per invoked skill,
        # each substituted separately with the same argument text. Skills
        # that weren't invoked stay at level 1: name + description only.
        messages.pop()
        for skill in invoked:
            content, found = substitute_arguments(
                load_skill_body(skill), arguments
            )
            if skill.get("context") == "fork":
                # Slash-invoking a forked skill runs its subagent; the
                # answer, not the body, enters this conversation.
                messages.append({
                    "role": "user",
                    "content": run_forked_skill(
                        client, skill, content, skills, lsp_client
                    ),
                })
                continue
            if arguments and not found:
                # The body takes no placeholders: pass the request along
                # after the instructions so it isn't lost.
                content += "\n\n" + arguments
            # Disclosure level 3: bodies name bundled files (scripts/,
            # references/, assets/) with paths relative to the skill's
            # own folder. Naming that folder alongside the instructions
            # lets the model join the two halves and reach the real path.
            skill_dir = os.path.dirname(skill["path"])
            header = (
                f"Skill: {skill['name']} (located at {skill_dir})\n"
                "Paths in the instructions below are relative to that folder."
            )
            messages.append({
                "role": "user",
                "content": header + "\n\n" + content,
            })

    answer = run_agent(client, messages, tools, skills, lsp_client)
    if answer is None:
        # The model never stopped requesting tools. Say so on stderr
        # (stdout stays clean) instead of looping until quota or timeout.
        print(
            f"Stopped after {MAX_ITERATIONS} iterations without a final answer.",
            file=sys.stderr,
        )
        return
    print(answer)


if __name__ == "__main__":
    main()
