# Pset 1 / Simple Coder Agent

## Instructions
1. Navigate inside of the `simplecoder-agent` directory
2. Navigate to the `.env` file and change the `AGENT_HOME_DIRECTORY` to reflect the home directory you want the agent to be in
   (Don't worry I've configured permissions so only child locations of the directory can be seen or edited by the agent)
3. Also change the `GEMINI_API_KEY` to your own.
4. Run `gcloud auth application-default login` so vertexAI works.
5. Run `conda create -n simplecoder python=3.12` or use python's built-in virtual environments
6. Run `conda activate simplecoder`
7. Run `pip install -r requirements.txt` to install required packages into your venv of choice
8. Run `pip install -e .` to install the modules needed to display to the console and run the application.
9. Run the `simplecoder` command to open a chat and begin communicating with the agent. To see the options for this application, run `simplecoder --help`.

