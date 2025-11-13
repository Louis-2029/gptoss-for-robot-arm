## responsibilities
Yi will support algorithm development and
software integration for real-time medical robotic systems, with a focus on computer vision, digital twins, and natural
language processing. 

Responsibilities include assisting with the development, and testing of real-time sensing,
computer vision, and control algorithms, as well as integrating software components. under the supervision of Manish
Sahu.

Specifically, focus on creating a natural language interface that allows surgeons to control an ENT surgical robotic systems using spoken commands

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
