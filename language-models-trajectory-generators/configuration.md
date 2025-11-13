conda create -n LLM_traj python=3.11 -y
conda activate LLM_traj

git clone --recurse-submodules https://github.com/kwonathan/language-models-trajectory-generators.git;

[//]: # (if XMem submodule not cloned)
cd language-models-trajectory-generators;
git clone https://github.com/hkchengrex/XMem.git
cd XMem
rm -rf .git (windows: rmdir /s /q .git)

[//]: # (install required packages)
cd language-models-trajectory-generators;
pip install -r requirements.txt;
if in windows:
    pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128 
    test by: python -c "import torch; print(torch.version.cuda)"
    pip install transformers==4.44.2(pip install --user transformers==4.44.2)
pip install -U git+https://github.com/luca-medeiros/lang-segment-anything.git;
mkdir XMem/saves; (windows: mkdir XMem\saves)
mkdir -p images/trajectory; (windows: mkdir images\trajectory)
wget -P XMem/saves https://github.com/hkchengrex/XMem/releases/download/v1.0/XMem.pth (windows: curl -L -o XMem\saves\XMem.pth https://github.com/hkchengrex/XMem/releases/download/v1.0/XMem.pth)

pip install numpy==1.26.2
pip install -U transformers kernels torch torchvision(if windows: pip install -U transformers kernels torch torchvision --user)
pip install accelerate ipykernel ipywidgets

## set openai api key
touch .env (win: type nul > .env)
OPENAI_API_KEY = ""

## install and config ollama
install ollama from https://ollama.com/download
ollama pull gpt-oss:20b
