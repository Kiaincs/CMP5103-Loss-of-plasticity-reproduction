import csv, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

torch.set_num_threads(1)
folder = "/content/drive/MyDrive/plasticity_results"
os.makedirs(folder, exist_ok=True)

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

def train_one_task(net, order, step_size, examples, seed):
    optimizer = torch.optim.SGD(net.parameters(), lr=step_size)
    rng = torch.Generator().manual_seed(seed)
    picks = torch.randperm(60000, generator=rng)[:examples]
    correct = 0
    for i in picks:
        image = x[i][order].unsqueeze(0)
        answer = y[i].unsqueeze(0)
        guess = net(image)
        correct += (guess.argmax() == answer).item()
        loss = F.cross_entropy(guess, answer)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return 100 * correct / examples

def run_backprop(fraction, seed, tasks):
    net = make_network(seed)
    name = f"{folder}/backprop_{int(fraction * 100)}_seed{seed}.csv"
    with open(name, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["task", "accuracy"])
        for task in range(tasks):
            task_seed = seed * 1000 + task
            order = make_shuffle(fraction, task_seed)
            accuracy = train_one_task(net, order, 0.01, 10000, task_seed)
            writer.writerow([task, accuracy])
            file.flush()
            print("shuffle", fraction, "seed", seed, "task", task, "accuracy", accuracy, flush=True)

for fraction in [1.0, 0.5, 0.1]:
    for seed in [0, 1, 2]:
        run_backprop(fraction, seed, tasks=100)
