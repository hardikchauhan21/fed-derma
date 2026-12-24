# FedDerm: training a skin lesion model across six hospitals without sharing images

Six hospital collections train one classifier together. The images stay where they are. Only small, masked model updates travel.

This is a follow-up to [FL-DermaBench](https://github.com/hardikchauhan21/FL-DermaBench), a team project that compared federated methods on 28×28 images split across four *simulated* hospitals. This project uses **real** hospital collections and full-size photos, and tests what the simulation could not show.

![Results](reports/results.png)

## What I found

**1. The standard benchmark leaks.** Fed-ISIC2019 is the usual dataset for this task. It splits photos at random, but one lesion often has several photos. As a result, 66% of its test images show a lesion that is also in the training set. I made a new split in which a lesion is only ever on one side.

| Same method, 5 seeds | Balanced accuracy |
|---|---|
| Published split | 64.1% ± 0.9 |
| Clean split | 50.9% ± 1.2 |

Within the published split, the model scores 65.4% on lesions it has seen and 57.2% on new ones. Every result below uses the clean split.

**2. The class mix matters more than the federated method.** Each hospital has its own mix of diagnoses, and most photos are harmless moles. Adjusting the loss for each hospital's own mix adds about 10 points. Switching from FedAvg to FedProx adds nothing.

| Clean split, 5 seeds | Balanced accuracy | Accuracy | Worst hospital |
|---|---|---|---|
| Each hospital alone | 30.0% ± 0.9 | | 24.2% |
| FedProx | 40.3% ± 1.6 | 67.9% | 33.5% |
| FedAvg | 41.0% ± 1.8 | 67.8% | 33.9% |
| SCAFFOLD | 44.2% ± 1.7 | 70.2% | 37.9% |
| FedAvg + adjusted | 50.9% ± 1.2 | 58.4% | 41.4% |
| **SCAFFOLD + adjusted** | **52.8% ± 1.4** | 58.8% | 45.2% |
| All images in one place | 47.3% ± 4.0 | 69.4% | 40.0% |
| All images in one place + adjusted | 53.7% ± 1.0 | 60.5% | 44.0% |

The best federated model is within 1 point of pooling all images. The adjustment has a price: plain accuracy falls by about 10 points, because the model stops defaulting to "mole".

**3. New hospitals are harder.** I left out one hospital at a time and tested on it (3 seeds). Average balanced accuracy was 41.7% for FedAvg and 50.0% with the adjustment. The adjustment helped at five of six hospitals and hurt at New York (42.2% to 36.4%).

**4. Local fine-tuning helps a little.** If each hospital trains the shared model further on its own images, average accuracy per hospital goes from 55.8% to 57.7%. It improved in 3 of 5 seeds, so this is weak evidence.

**5. Strong privacy is expensive here.** With a guarantee per *lesion*, a linear classifier drops from 41.4% (no noise) to 36.5% (ε = 8), 29.8% (ε = 3) and 22.4% (ε = 1). Guessing gives 12.5%. Small hospitals pay the most, because the same noise covers fewer patients.

## How it works

```
hospital 0..5                                   server
own images -> frozen DINOv2 -> small classifier
train locally, subtract old weights
add pairwise masks  ---- masked update ---->    add up all six, masks cancel
                    <--- new shared model ---   sees only the sum
```

- **Frozen backbone.** DINOv2-base turns each photo into 1,536 numbers once. Only a small classifier is trained and sent, so a round is quick on a CPU.
- **Secure aggregation.** Each pair of hospitals agrees on a secret (X25519) and adds masks that cancel in the sum. The server cannot read a single hospital's update.
- **Differential privacy.** Clipping and noise per lesion, with my own Rényi accountant. The tests check it against the exact formula.
- **Real processes.** A FastAPI server and six separate hospital programs trained for 20 rounds in 20 seconds. All six ended with the same model. After one round it matched the simulation to 8 decimal places. After 20 rounds rounding differences had grown to 0.006 in a single weight.

## Run it

```bash
pip install -e ".[dev]"
pytest                                   # no data needed
python scripts/make_features.py --help   # data sources and feature extraction
python scripts/run_study.py leak methods tuned_locally new_hospital privacy --seeds 5
python scripts/split_data.py && python scripts/run_demo.py    # server + six programs
cp .env.example .env && docker compose up --build             # the same in containers
```

## Limits

- Not a medical device. About half of melanomas (53% ± 8) are recognised as melanoma.
- The "hospitals" are real collections, but they run on one computer. Network failures and dropouts are not tested: with secure aggregation, a round waits until every hospital has answered.
- The server sees no single update, but it could still learn from the *sum*. Secure aggregation and differential privacy have not been combined in the server program.
- DINOv2 was trained on public web images. Some public ISIC photos may be among them.
- Settings were chosen on validation images of one seed.
- Rare classes have few test images, so their scores move a lot between seeds.

## Sources

Data: [Fed-ISIC2019](https://huggingface.co/datasets/flwrlabs/fed-isic2019) from [FLamby](https://arxiv.org/pdf/2210.04620), images from the ISIC 2019 challenge (CC BY-NC, so research use only). The leak in ISIC 2019 was also measured by [others](https://www.mdpi.com/2076-3417/16/23/11866), and [DermaMNIST has a similar problem](https://arxiv.org/abs/2401.14497). What I add is the count per hospital, the effect on federated training, and a clean federated split.

Image features come from [DINOv2](https://github.com/facebookresearch/dinov2) (Apache 2.0). This is a separate follow-up to [FL-DermaBench](https://github.com/hardikchauhan21/FL-DermaBench), a team project by Pranav Mahajan, Hardik Chauhan, Sumukh Chaturvedi and Ankush Gaur. None of its code is used here.

## License

The code is under the [MIT license](LICENSE). The ISIC photos are CC BY-NC and are not included, so a model trained on them is for non-commercial use only.

## Credits

Built by [Hardik Chauhan](https://github.com/hardikchauhan21), with help from Claude (Anthropic).
