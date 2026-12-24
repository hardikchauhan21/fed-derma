# Interview guide

## In 30 seconds

"In a team project we compared federated learning methods for skin lesions, but our hospitals were simulated. I followed up on my own with six real hospital collections. First I found that two thirds of the test images in the standard benchmark show a lesion that is also in training. After fixing that, the score fell from 64 to 51 percent. Then I showed that correcting for each hospital's mix of diagnoses matters more than the choice of federated method: it adds about 10 points and gets within 1 point of pooling all the data. I also built the real thing: a server and hospital programs with secure aggregation."

Say "our team" for FL-DermaBench and "I" for this follow-up.

## Questions you should expect

**What is balanced accuracy, and why use it?**
The average of the recall of each class. Most photos are harmless moles, so a model that always says "mole" gets high accuracy and is useless. Balanced accuracy gives each of the 8 classes the same weight.

**How did you find the leak?**
I joined the benchmark to the original ISIC metadata, which has a lesion ID. Then I counted test images whose lesion is also in training: 66% overall, 93% in Barcelona, 3% in New York.

**How do you know the leak caused the drop?**
The two test sets differ, so the drop is not a perfect measure. The better evidence is inside the published split: the same model scores 65% on seen lesions and 57% on new ones.

**What does "adjusted" do?**
Logit adjustment. During training I add the log of the hospital's class shares to the scores. The model then does not need to learn "moles are common here" and learns what the lesion looks like instead. At prediction time nothing is added.

**Why is that good for federated learning in particular?**
Hospitals disagree partly because their class mixes differ. If each corrects for its own mix, their updates point in a more similar direction.

**What does SCAFFOLD do?**
Each hospital's training drifts towards its own data. SCAFFOLD keeps a correction that estimates this drift and subtracts it.

**Why did FedProx not help?**
It pulls local weights back to the shared ones. That limits drift but also learning. With one local pass per round there is little drift to limit.

**Explain secure aggregation.**
Two hospitals share a secret that the server does not know. One adds a random mask and the other subtracts it. The server adds all updates, the masks cancel, and only the sum is left. It needs at least three hospitals. With two, each could subtract its own update and read the other's.

**What if the server swaps the keys?**
Then it could read updates. Each hospital prints a short fingerprint of all keys, which staff can compare over the phone.

**How is differential privacy different?**
Secure aggregation hides updates from the server. Differential privacy limits what the *final model* can reveal about one lesion. They solve different problems.

**Why per lesion and not per image?**
A lesion can have many photos. Protecting one photo would still leave the others to give the patient away. Per patient would be better, but the dataset has no patient ID.

**Would you use ε = 3 in practice?**
Not with this amount of data. Accuracy falls from 41 to 30 percent. With more lesions the same noise would matter less.

**What failed?**
Local fine-tuning only helped in 3 of 5 seeds. The adjustment hurt at New York when it was left out. FedProx added nothing.

**What would you do next?**
Handle hospitals that drop out in a round, combine both privacy tools in the server, and train part of the backbone.

## Numbers to remember

| | |
|---|---|
| Images, hospitals, classes | 23,247, 6, 8 |
| Leak | 66% of test images |
| Published and clean split | 64% and 51% |
| FedAvg, best federated, pooled | 41%, 53%, 54% |
| Unseen hospital, before and after the adjustment | 42% and 50% |
