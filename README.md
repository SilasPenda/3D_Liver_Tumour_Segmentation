# Liver_Tumour_Segmentation_2D

Clone this repo and cd into it

Create a Virtual environment.
```
python -m venv venv
```

Activate Virtual environment

Windows
```
venv\scripts\activate
```
Linux
```
source/venv/bin/activate
```

Install requirements
```
pip install -r requirements.txt
```

Edit config.yaml file with appropriate paths

Start training
```
python train.py --epochs 50
```

Inferencing
```
python segment.py --input_dir <dir path> --output_dir <dir_path>
```
