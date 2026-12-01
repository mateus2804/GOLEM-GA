from dataset.synthetic_dataset import SyntheticDataset
from optimizer import run_golem_ga, GOLEM_GA

n, d = 1000, 20
graph_type, degree = 'ER', 4    # ER2 graph
B_scale = 1.0
noise_type = 'gaussian_ev'

dataset = SyntheticDataset(n, d, graph_type, degree, noise_type, B_scale, seed=1)

print("dataset.X.shape: {}".format(dataset.X.shape))
print("dataset.B.shape: {}".format(dataset.B.shape))
print("dataset.B_bin.shape: {}".format(dataset.B.shape))

# print(dataset.B)

golem_ga = GOLEM_GA(dataset.X, 2e-2, 5.0)

print(run_golem_ga(golem_ga))


