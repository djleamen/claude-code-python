[![progress-banner](https://backend.codecrafters.io/progress/claude-code/cd78dbdb-575a-40e7-9319-888c5073124d)](https://app.codecrafters.io/users/djleamen?r=2qF)

# claude-code-python

A small command-line coding agent. You give it a prompt, and it lets the model read files, write
files and run shell commands until the job is done. It is one Python file, written for the
CodeCrafters ["Build Your own Claude Code"](https://codecrafters.io/challenges/claude-code)
challenge.

![The agent running three tool calls, then answering, and the error shown when no API key is set](docs/demo.png)

*This run used a scripted stand-in for the model, so it needed no API key. The agent loop, the
tool calls and the files are real.*

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.14 if necessary, and an
[OpenRouter](https://openrouter.ai/) API key.

```sh
export OPENROUTER_API_KEY=your_key
./your_program.sh -p "Find the TODOs in notes.md and save them to todos.txt"
```

| Variable | Default | What it does |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | none, required | Your API key |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Any other OpenAI-compatible endpoint |

The model is set in `app/main.py` (`anthropic/claude-haiku-4.5`).

> [!WARNING]
> The agent doesn't ask before it writes a file or runs a command. Use it in a folder you don't
> mind it changing.

## How it works

```mermaid
flowchart LR
    prompt[Prompt] --> model[Model]
    model -->|tool calls| tools[Read, Write, Bash]
    tools -->|results| model
    model -->|no more tool calls| answer[Printed answer]
```

| Tool | What it does |
| --- | --- |
| `Read` | Returns a file's text |
| `Write` | Creates or overwrites a file |
| `Bash` | Runs a shell command, with a 30-second limit, and returns its output |

If a tool fails, or the model asks for a tool that doesn't exist, the error goes back to the model
as text so it can try something else.

Each run is a single prompt. There is no chat mode, and nothing is saved between runs.
