# Using kika from an AI assistant

```{admonition} At a glance
:class: note
**You want:** to ask Claude, or another assistant, about the evaluations on your computer.
**You need:** kika installed, one or more folders of ENDF, ACE or GNDS files, and a program that
connects to local MCP servers (Claude Desktop, Claude Code, VS Code and others). For
measurements, the X4Pro SQLite database of EXFOR.
**You get:** answers and figures computed by kika from your files, in the assistant's chat.
```

`kika mcp` is a server of the [Model Context Protocol](https://modelcontextprotocol.io). The
assistant's program starts it on your computer and talks to it directly; it opens no port. It
**reads** the files in the folders you give and changes none. What it reads for a question (values,
a figure, a list of file paths) goes to the assistant, so it leaves your computer if the assistant
runs in the cloud. Do not serve a folder whose data you may not share.

## Find the command

The assistant's program does not know your Python environment, so it needs the full path of the
`kika` command. With the environment active:

```
where kika          (Windows)
which kika          (macOS, Linux)
```

## Connect Claude Desktop

Open *Settings*, then *Developer*, then *Edit Config*, and add kika to the file, with your own paths:

```json
{
  "mcpServers": {
    "kika": {
      "command": "C:\\Users\\me\\venv\\Scripts\\kika.exe",
      "args": ["mcp", "D:\\data\\endfb81", "D:\\data\\jeff40", "--exfor", "D:\\data\\x4sqlite1.db"]
    }
  }
}
```

Each folder is served with its subfolders. `--exfor` is optional; without it the
`KIKA_X4PRO_DB_PATH` variable is used if it is set. Quit Claude Desktop completely and open it again.

## Connect another program

In Claude Code, `--scope user` makes it available in every project:

```
claude mcp add --scope user kika -- /path/to/kika mcp /data/endfb81 /data/jeff40
```

Any other program that starts local (stdio) MCP servers takes the same command and arguments.
ChatGPT connects to servers on the internet, not to a command on your computer, so it cannot use this one directly.

## Ask

- *Which iron evaluations do I have?*
- *Plot the Fe-56 capture cross section of JEFF-4.0 and ENDF/B-VIII.1 with the difference below.*
- *Compare them in five groups between 1 keV and 1 MeV. Where do they differ most?*
- *Which elastic angular distributions of Fe-56 are there in EXFOR around 2 MeV?*
- *Check this evaluation and explain the defects.*

| Tool | What it does |
|---|---|
| `list_evaluations` | ENDF and ACE files, by nuclide, from their headers |
| `describe_file` | the format of a file and its reactions |
| `get_values` | values at given energies, or averages over groups; with several curves, their differences |
| `plot` | a figure of evaluations and measurements, with uncertainty bands or a difference panel |
| `search_exfor` | EXFOR datasets by target, reaction, quantity, author, year and energy |
| `get_exfor` | the points of a dataset, with their errors |
| `check_evaluation` | the findings of {py:func}`kika.check` |

Cross sections of a file with resonance parameters are reconstructed at 0 K. An ACE table is
at its own temperature, and the result says when curves of both kinds are together. The assistant
can misread a result: for a number you will use, ask which file and reaction it came from.

## What can go wrong

- **The program does not list kika.** The path of the command is wrong, or a folder does not exist.
  Run the same command in a terminal: it prints the reason and stops. If it prints nothing and
  waits, it works; stop it with Ctrl+C.
- **The first question about a heavy nuclide fails after a few minutes.** The reconstruction of its resonances
  took longer than the program waits. kika goes on with it and keeps the result, so ask again a
  few minutes later.
- **"... is outside the folders this server may read".** Add the folder to the arguments and restart the program.
- **"this server has no EXFOR database".** Give `--exfor` and the path of the X4Pro SQLite file.

## How it works

The tools call the functions documented in this guide: {py:func}`kika.plotting.plottable` for the curves,
{py:func}`kika.check` for the checks and {py:mod}`kika.exfor` for the measurements. Nothing is computed
only for the assistant.
