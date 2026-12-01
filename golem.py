import numpy as np
from scipy.linalg import expm
from pymoo.core.problem import Problem

class GOLEM():
    def __init__(self, X, LAMBDA_1, LAMBDA_2, th=0.3):
        self.X = X
        self.LAMBDA_1 = LAMBDA_1
        self.LAMBDA_2 = LAMBDA_2
        self.th = th
        self.n = self.X.shape[0]
        self.dim = self.X.shape[1]

    def gaussian_MLE(self, W):
        n = self.n
        d = self.dim

        R = self.X - self.X @ W
        least_squares = 1 / (2 * n) * (R ** 2).sum()

        # Evita log(0) caso o ajuste seja perfeito
        if least_squares <= 1e-12:
            least_squares = 1e-12

        # slogdet calcula o sinal (sign) e o logaritmo do valor absoluto (logdet) diretamente
        sign, logdet = np.linalg.slogdet(np.identity(d) - W)

        # Se sign == 0 (matriz singular, det=0) ou logdet não for finito, 
        # retorna infinito positivo para o GA descartar essa solução inválida
        if sign == 0 or not np.isfinite(logdet):
            return np.inf

        return (d / 2 * np.log(least_squares) - logdet + d / 2 * np.log(2 * n))

    def l1_pen(self, W):
        return np.abs(W).sum()

    def l0_pen(self, W):
        return sum([1 for p in np.asb(W) if p > self.th])
    
    def acyclic_restriction(self, W):
        W_squared = W * W

        return np.trace(expm(W_squared)) - self.dim

    def cost_function(self, W, pen_type=1):
        if pen_type == 1:
            return (self.gaussian_MLE(W) + self.LAMBDA_1 * self.l1_pen(W) + self.LAMBDA_2 * self.acyclic_restriction(W))
        elif pen_type == 0:
            return (self.gaussian_MLE(W) + self.LAMBDA_1 * self.l0_pen(W) + self.LAMBDA_2 * self.acyclic_restriction(W))



class GOLEM_GA(Problem):
    def __init__(self, X, LAMBDA_1=0.1, LAMBDA_2=0.1, th=0.3, pen_type=1) :
        self.golem = GOLEM(X, LAMBDA_1, LAMBDA_2, th)
        self.dim = self.golem.dim
        self.pen_type = pen_type

        upper_bounds = np.full((self.dim, self.dim), 3.0)
        np.fill_diagonal(upper_bounds, 0)
        upper_bounds = upper_bounds.ravel()
        lower_bounds = -upper_bounds

        super().__init__(
        n_var = self.dim**2,
        n_obj = 1,
        n_ieq_constr = 0,
        xl = lower_bounds,
        xu = upper_bounds
        )
        
    def _evaluate(self, x, out, *args, **kwargs):
        F = np.zeros(len(x))

        for i in range(len(x)):
            F[i] = self.golem.cost_function(x[i].reshape(self.dim, self.dim), self.pen_type)

        out["F"] = F.reshape(-1, 1)