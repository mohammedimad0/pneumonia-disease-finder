# Pneumonia Disease Finder

Choose a chest X-ray and a neural network looks for signs of pneumonia. The model runs inside your browser, so the picture is never uploaded.

**Live site: https://mohammedimad0.github.io/pneumonia-disease-finder/**

> A student project, not a medical test. Don't use it to decide about anyone's health.

## Results

Measured on 892 X-rays from patients who were not used in training.

| | Trained model | On the website |
|---|---|---|
| Accuracy | 96.5% | 96.4% |
| Pneumonia found (sensitivity) | 637 of 660 | 636 of 660 |
| Healthy cleared (specificity) | 224 of 232 | 224 of 232 |
| ROC AUC | 0.995 | 0.995 |

The website column comes from running the site's own code in Chromium on every test X-ray. The Flask API uses 16-bit TensorFlow Lite weights and scores 96.2%. All numbers are in `model/metrics.json`, except the API's.

## How it works

1. `ml/prepare.py` reads the 5,856 X-rays, drops 32 exact copies, and splits them **by patient**: 4,034 for training, 898 for validation, 892 for testing. The dataset's own folders share patient numbers between train and test, which can make a model look better than it is.
2. `ml/train.py` starts from MobileNetV2 trained on ImageNet, trains a new last layer, then fine-tunes the last blocks. Class weights balance the uneven data. The cut-off (0.55) was chosen on the validation patients only.
3. The model also returns a 7x7 class activation map, which the site paints over the X-ray to show what raised the score.
4. `ml/to_browser.py` converts the model for TensorFlow.js. The React site in `web/` runs it.

**A bug worth knowing about:** at first the website wrongly flagged twice as many healthy X-rays as the trained model did. Browsers resize pictures differently from Pillow, and they apply colour profiles that Pillow ignores. `web/src/model.js` now repeats the training steps exactly.

## Limits

- Trained only on children aged 1 to 5 from one hospital in Guangzhou, China. Adults and other X-ray machines were not tested.
- Healthy and pneumonia X-rays in this dataset can differ in ways that are not medical, such as contrast. Some of the score may come from that.
- It only knows pneumonia or not, and it will score any black and white picture.

## Run it

The website with its API (needs Python 3.10 to 3.13):

```
pip install -r requirements.txt
python api/app.py
```

Open http://localhost:5000, or send an X-ray to the API:

```
curl -F image=@docs/examples/xray-1.webp http://localhost:5000/api/predict
```

Change the website (needs Node.js): `cd web`, `npm install`, then `npm run dev`. `npm run build` updates `docs/`, which is what GitHub Pages serves.

Train it again: download the dataset below, then

```
python ml/prepare.py path/to/chest_xray
python ml/train.py
python ml/to_browser.py
```

Training took about 20 minutes on two CPU cores. Retraining rewrites `model/metrics.json` without the `website_test` numbers, which the site needs. Copy `test` to `website_test`, or measure the site again.

Tests: `python -m pytest tests`

## Data

Kermany, Zhang and Goldbaum, [Labeled Chest X-Ray Images](https://data.mendeley.com/datasets/rscbjbr9sj/2), CC BY 4.0. The four example images are from the test patients, drawn at random and made smaller.
