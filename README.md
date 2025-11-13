## responsibilities
In this new branch, a new problem is defined as here:
```text
In a simulation environment, there is a robot holding a camera and two canned food items. Currently the camera is looking at the first canned food and we want the camera to look at the second canned food.
```



## stage 1 work
Reproduce `Language Models as Zero-Shot Trajectory Generators` work, from https://github.com/kwonathan/language-models-trajectory-generators

### environment setup
```bash 
conda create -n LLM_traj python=3.11 -y
conda activate LLM_traj

git clone --recurse-submodules https://github.com/kwonathan/language-models-trajectory-generators.git;
cd language-models-trajectory-generators;
pip install -r requirements.txt;
pip install -U git+https://github.com/luca-medeiros/lang-segment-anything.git;
mkdir XMem/saves;
mkdir -p images/trajectory;
wget -P XMem/saves https://github.com/hkchengrex/XMem/releases/download/v1.0/XMem.pth

pip install numpy==1.26.2 torch==2.3.1 torchvision==0.18.1
```

environment file
## set openai api key
touch .env (win: type nul > .env)
OPENAI_API_KEY = ""

## install and config ollama
install ollama from https://ollama.com/download
ollama pull gpt-oss:20b

gitignore file
```text
/language-models-trajectory-generators/XMem/saves/XMem.pth
/language-models-trajectory-generators-origin/XMem/saves/XMem.pth
```
