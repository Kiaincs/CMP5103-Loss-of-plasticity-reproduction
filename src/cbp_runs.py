import csv, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

torch.set_num_threads(1)
folder = "/content/drive/MyDrive/plasticity_results"
os.makedirs(folder, exist_ok=True)

# Settings
STEP_SIZE = 0.01          # how big each learning step is
EXAMPLES = 10000          # pictures per task
REPLACEMENT_RATE = 1e-4   # share of old-enough units replaced at each step
DECAY = 0.99              # how slowly the usefulness score changes
MATURITY = 100            # a new unit is safe for this many steps

data = datasets.MNIST("data", train=True, download=True)
x = data.data.reshape(60000, 784).float() / 255
y = data.targets

def make_shuffle(fraction, seed):
    rng = torch.Generator().manual_seed(seed)
    order = torch.arange(784)
    k = int(784 * fraction)
    chosen = torch.randperm(784, generator=rng)[:k]
    order[chosen] = chosen[torch.randperm(k, generator=rng)]
    return order

def make_network(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(784, 100), nn.ReLU(),
        nn.Linear(100, 100), nn.ReLU(),
        nn.Linear(100, 100), nn.ReLU(),
        nn.Linear(100, 10))
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
    return net

class ContinualBackprop:
    def __init__(self, net):
        self.layers = [net[0], net[2], net[4], net[6]]
        self.usefulness = [torch.zeros(100) for _ in range(3)]
        self.age = [torch.zeros(100) for _ in range(3)]
        self.to_replace = [0.0, 0.0, 0.0]

    def forward(self, image):
        # Normal forward pass, but we keep the output of every hidden unit
        outputs = []
        for layer in self.layers[:3]:
            image = torch.relu(layer(image))
            outputs.append(image.detach()[0])
        return self.layers[3](image), outputs

    @torch.no_grad()
    def replace_units(self, outputs):
        for l in range(3):
            w_in = self.layers[l]
            w_out = self.layers[l + 1]
            self.age[l] += 1

            # 1. Score every unit (equation 1 in the paper)
            now = outputs[l].abs() * w_out.weight.abs().sum(dim=0)
            self.usefulness[l] = DECAY * self.usefulness[l] + (1 - DECAY) * now

            # 2. Count how many units should be replaced
            old_enough = self.age[l] > MATURITY
            self.to_replace[l] += old_enough.sum().item() * REPLACEMENT_RATE

            # 3. Replace the least useful unit with a fresh one
            if self.to_replace[l] >= 1:
                score = self.usefulness[l].clone()
                score[~old_enough] = float("inf")
                worst = score.argmin().item()
                limit = (6 / w_in.in_features) ** 0.5
                w_in.weight[worst] = torch.empty(w_in.in_features).uniform_(-limit, limit)
                w_in.bias[worst] = 0
                w_out.weight[:, worst] = 0
                self.usefulness[l][worst] = 0
                self.age[l][worst] = 0
                self.to_replace[l] -= 1

def train_one_task(net, cbp, order, seed):
    optimizer = torch.optim.SGD(net.parameters(), lr=STEP_SIZE)
    rng = torch.Generator().manual_seed(seed)
    picks = torch.randperm(60000, generator=rng)[:EXAMPLES]
    correct = 0
    for i in picks:
        image = x[i][order].unsqueeze(0)
        answer = y[i].unsqueeze(0)
        guess, outputs = cbp.forward(image)
        correct += (guess.argmax() == answer).item()
        loss = F.cross_entropy(guess, answer)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        cbp.replace_units(outputs)
    return 100 * correct / EXAMPLES

def run_cbp(fraction, seed, tasks):
    net = make_network(seed)
    cbp = ContinualBackprop(net)
    name = f"{folder}/cbp_{int(fraction * 100)}_seed{seed}.csv"
    with open(name, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["task", "accuracy"])
        for task in range(tasks):
            task_seed = seed * 1000 + task
            order = make_shuffle(fraction, task_seed)
            accuracy = train_one_task(net, cbp, order, task_seed)
            writer.writerow([task, accuracy])
            file.flush()
            print("CBP shuffle", fraction, "seed", seed, "task", task, "accuracy", accuracy, flush=True)

for fraction in [1.0, 0.5, 0.1]:
    for seed in [0, 1, 2]:
        run_cbp(fraction, seed, tasks=100)
