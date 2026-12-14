import argparse
import json
import os
import subprocess
import sys

from openai import OpenAI

# CodeCrafters sets OPENROUTER_API_KEY and OPENROUTER_BASE_URL when it runs your tests.
# To run your program locally, set OPENROUTER_API_KEY to your own OpenRouter key.
API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# CodeCrafters sets OPENROUTER_MODEL to anthropic/claude-haiku-4.5 when it runs your tests. Locally, you can set it to any model.
MODEL = os.getenv("OPENROUTER_MODEL", default="anthropic/claude-haiku-4.5")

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


def execute_tool(tool_call):
    """Run one tool call and return its result as a string."""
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
        return f"Wrote {len(arguments['content'])} bytes to {arguments['file_path']}"
    if tool_call.function.name == "Bash":
        # shell=True so the command runs exactly as the model wrote it,
        # in this program's working directory. Capture both streams:
        # the model needs stderr to understand failures.
        result = subprocess.run(
            arguments["command"],
            shell=True,
            capture_output=True,
            text=True,
        )
        output = result.stdout + result.stderr
        if output:
            return output
        # Silent success (e.g. rm): tell the model it worked.
        return f"Command completed with exit code {result.returncode}"
    raise ValueError(f"Unknown tool: {tool_call.function.name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. CodeCrafters sets it when you run `codecrafters test` or `codecrafters submit`. To run your program directly, set it to your own OpenRouter key.")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # The conversation history. It persists across loop iterations and grows:
    # user prompt, assistant replies, tool results, assistant replies, ...
    messages = [{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message

        # Record the assistant's response in the history, tool calls and all.
        # model_dump() turns the SDK object back into the plain dict the API expects.
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            # No tools requested: this is the final answer.
            print(message.content)
            break

        # Execute each requested tool and feed the result back to the model
        # instead of printing it. The tool_call_id links result to request.
        for tool_call in message.tool_calls:
            result = execute_tool(tool_call)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })


if __name__ == "__main__":
    main()