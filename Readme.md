


### Clean install Python install
MacOS with Apple Silicon uses Rosetta to bridge libraries targeting Intel architecture.   These library dependency mismatches can cause runtime errors.   These steps are to cleanup and rebaseline the python installation to x64_Arm


#### Diagnostics

>> python -c "import platform; print(platform.machine())"
arm64 is good. x86_64 is not. 

> which python
/usr/local/bin/ bad.   /opt/homebrew/bin/ good. 

#### Cleanup of old crud. 

1. Cleanup Anaconda if installed. 
conda install anaconda-clean. 
anaconda-clean --yes. 

2. Cleanup  config
clear conda references, if any, from ~/.bash_profile.  
rm -rf /Users/naraen/opt/anaconda3. 

#### New Install
brew install python. 
pip install --upgrade pip. 
pip install ultralytics opencv-python-headless numpy scikit-image. 

### Create python env
/opt/homebrew/bin/python3 -m venv _pyenv
source _pyenv/bin/activate