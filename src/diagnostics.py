import csv, os, sys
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

def measure(net, seed):
    # Look inside the network with 2,000 random pictures before each task
    rng = torch.Generator().manual_seed(seed)
    order = make_shuffle(1.0, seed)
    h = x[torch.randperm(60000, generator=rng)[:2000]][:, order]
    dead, rank = 0, 0
    with torch.no_grad():
        for layer in [net[0], net[2], net[4]]:
            h = torch.relu(layer(h))
            # A unit is dead if it outputs zero for every picture
            dead += (h.sum(dim=0) == 0).sum().item()
            # Effective rank (equation 2 in the paper)
            s = torch.linalg.svdvals(h)
            p = s / s.sum()
            p = p[p > 0]
            rank += torch.exp(-(p * p.log()).sum()).item() / 3
        weights = [layer.weight for layer in net if isinstance(layer, nn.Linear)]
        total = sum(w.abs().sum().item() for w in weights)
        size = total / sum(w.numel() for w in weights)
    return 100 * dead / 300, size, rank

def train_one_task(net, cbp, order, seed, method):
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
        if method == "cbp":
            cbp.replace_units(outputs)
    return 100 * correct / EXAMPLES

def run(method, seed, tasks):
    net = make_network(seed)
    cbp = ContinualBackprop(net)
    name = f"{folder}/diagnostics_{method}_seed{seed}.csv"
    with open(name, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["task", "dead_percent", "weight_size", "effective_rank", "accuracy"])
        for task in range(tasks):
            task_seed = seed * 1000 + task
            dead, size, rank = measure(net, task_seed)
            order = make_shuffle(1.0, task_seed)
            accuracy = train_one_task(net, cbp, order, task_seed, method)
            writer.writerow([task, dead, size, rank, accuracy])
            file.flush()
            print("diagnostics", method, "seed", seed, "task", task, "dead", round(dead, 1),
                  "weights", round(size, 4), "rank", round(rank, 1), "accuracy", accuracy, flush=True)

# Usage: python diagnostics.py backprop   or   python diagnostics.py cbp
for seed in [0, 1, 2]:
    run(sys.argv[1], seed, tasks=60)
