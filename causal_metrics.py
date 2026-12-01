import numpy as np
import networkx as nx
from itertools import combinations


def threshold_matrix(W_est: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """
    Converte uma matriz de pesos contínuos em uma matriz de adjacência binária
    aplicando um limiar (threshold) e zerando a diagonal principal.
    """
    B_est = (np.abs(W_est) >= threshold).astype(int)
    np.fill_diagonal(B_est, 0)
    return B_est


def is_dag(B: np.ndarray) -> bool:
    """
    Verifica se a matriz de adjacência binária representa um DAG válido.
    """
    G = nx.DiGraph(B)
    return nx.is_directed_acyclic_graph(G)


def structural_hamming_distance(B_true: np.ndarray, B_est: np.ndarray) -> int:
    """
    Calcula o SHD (Structural Hamming Distance) padrão da literatura de descoberta causal
    (mesma definição usada no NOTEARS / GOLEM / cdt).
    
    Conta:
      - Arestas extras (falsos positivos)
      - Arestas faltantes (falsos negativos)
      - Arestas invertidas (conta como 1 erro, não 2)
    """
    B_true = (B_true != 0).astype(int)
    B_est = (B_est != 0).astype(int)
    
    # Diferenças brutas
    diff = B_true - B_est
    
    # Arestas presentes em B_est mas ausentes em B_true (inclui inversões)
    extra_or_rev = (diff == -1)
    # Arestas presentes em B_true mas ausentes em B_est (inclui inversões)
    missing_or_rev = (diff == 1)
    
    # Identifica inversões: (i -> j) em true e (j -> i) em est
    reversals = np.logical_and(extra_or_rev, missing_or_rev.T)
    num_reversals = np.sum(reversals) // 2
    
    # Remove as inversões da contagem de extras e faltantes para não penalizar em dobro
    num_extra = np.sum(extra_or_rev) - np.sum(reversals)
    num_missing = np.sum(missing_or_rev) - np.sum(reversals)
    
    return int(num_extra + num_missing + num_reversals)


def structural_intervention_distance(B_true: np.ndarray, B_est: np.ndarray) -> int:
    """
    Calcula o SID (Structural Intervention Distance) proposto por Peters & Bühlmann (2015).
    Mede o número de distribuições intervencionais p(x_j | do(x_i)) incorretas
    inferidas pelo grafo estimado em relação ao grafo verdadeiro.
    
    Nota: Requer que ambos os grafos sejam DAGs.
    """
    B_true = (B_true != 0).astype(int)
    B_est = (B_est != 0).astype(int)
    
    G_true = nx.DiGraph(B_true)
    G_est = nx.DiGraph(B_est)
    
    if not nx.is_directed_acyclic_graph(G_true):
        raise ValueError("B_true deve ser um DAG válido para calcular o SID.")
    if not nx.is_directed_acyclic_graph(G_est):
        raise ValueError("B_est deve ser um DAG válido para calcular o SID.")
    
    d = B_true.shape[0]
    sid = 0
    
    for i in range(d):
        parents_est = set(G_est.predecessors(i))
        descendants_true = nx.descendants(G_true, i)
        
        for j in range(d):
            if i == j:
                continue
            
            # Caso 1: j está nos pais estimados de i, mas j é descendente de i no grafo verdadeiro
            # (introduz viés pós-tratamento ao ajustar pelos pais)
            if j in parents_est and j in descendants_true:
                sid += 1
                continue
            
            # Caso 2: j é filho direto de i no grafo estimado, mas não é descendente no verdadeiro
            # (ou vice-versa com caminhos causais não bloqueados)
            # Verificação formal do critério back-door usando Z = parents_est
            if not _is_valid_adjustment_set(G_true, i, j, parents_est):
                sid += 1
                
    return sid


def _is_valid_adjustment_set(G: nx.DiGraph, x: int, y: int, Z: set) -> bool:
    """
    Verifica se Z é um conjunto de ajuste válido (critério back-door generalizado / Perković et al.)
    para estimar o efeito causal de x em y no DAG G.
    """
    # 1. Nenhum nó em Z pode ser descendente de x em G (exceto se não estiver em caminho causal, 
    # mas na regra padrão de ajuste de pais, Z não pode conter descendentes de x que estejam 
    # em caminhos direcionados de x para y).
    descendants_x = nx.descendants(G, x)
    # Caminhos direcionados de x para y
    causal_nodes = set()
    for path in nx.all_simple_paths(G, x, y):
        causal_nodes.update(path[1:])
        
    forbidden = set()
    for node in causal_nodes:
        forbidden.add(node)
        forbidden.update(nx.descendants(G, node))
        
    if Z.intersection(forbidden):
        return False
    
    # 2. Z bloqueia todos os caminhos não-causais (back-door) entre x e y.
    # Cria o grafo próprio (remove as arestas saindo de x que pertencem a caminhos causais para y)
    G_proper = G.copy()
    for neighbor in list(G_proper.successors(x)):
        if neighbor in causal_nodes:
            G_proper.remove_edge(x, neighbor)
            
    # Verifica d-separação entre x e y dado Z em G_proper
    return nx.is_d_separator(G_proper, {x}, {y}, Z)


def classification_metrics(B_true: np.ndarray, B_est: np.ndarray) -> dict:
    """
    Calcula métricas clássicas de classificação de arestas direcionadas:
    TPR (Recall), FDR (False Discovery Rate), FPR, Precision e F1-Score.
    """
    B_true = (B_true != 0).astype(int)
    B_est = (B_est != 0).astype(int)
    
    d = B_true.shape[0]
    # Total de pares ordenados possíveis (excluindo auto-loops)
    total_possible = d * (d - 1)
    
    tp = np.sum((B_true == 1) & (B_est == 1))
    fp = np.sum((B_true == 0) & (B_est == 1))
    fn = np.sum((B_true == 1) & (B_est == 0))
    tn = total_possible - (tp + fp + fn)
    
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Recall / Sensitivity
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0  # False Discovery Rate
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # False Positive Rate
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * tpr) / (precision + tpr) if (precision + tpr) > 0 else 0.0
    
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TPR": round(float(tpr), 4),
        "FDR": round(float(fdr), 4),
        "FPR": round(float(fpr), 4),
        "Precision": round(float(precision), 4),
        "F1": round(float(f1), 4),
    }


def skeleton_metrics(B_true: np.ndarray, B_est: np.ndarray) -> dict:
    """
    Calcula SHD e F1 ignorando a direção das arestas (apenas o esqueleto não-direcionado).
    Útil para avaliar se o algoritmo encontrou as conexões corretas mesmo errando a direção.
    """
    S_true = ((B_true + B_true.T) != 0).astype(int)
    S_est = ((B_est + B_est.T) != 0).astype(int)
    
    # Pega apenas o triângulo superior para não contar arestas não-direcionadas duas vezes
    iu = np.triu_indices_from(S_true, k=1)
    s_t = S_true[iu]
    s_e = S_est[iu]
    
    tp = np.sum((s_t == 1) & (s_e == 1))
    fp = np.sum((s_t == 0) & (s_e == 1))
    fn = np.sum((s_t == 1) & (s_e == 0))
    
    shd_skeleton = int(fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "Skeleton_SHD": shd_skeleton,
        "Skeleton_F1": round(float(f1), 4),
    }


def weight_error_metrics(W_true: np.ndarray, W_est: np.ndarray) -> dict:
    """
    Calcula erros contínuos entre a matriz de pesos verdadeira (W_true) e a estimada (W_est).
    """
    diff = W_true - W_est
    frobenius_norm = np.linalg.norm(diff, ord="fro")
    mse = np.mean(diff ** 2)
    mae = np.mean(np.abs(diff))
    
    return {
        "Frobenius_Error": round(float(frobenius_norm), 4),
        "MSE": round(float(mse), 4),
        "MAE": round(float(mae), 4),
    }


def evaluate_causal_discovery(
    W_true: np.ndarray,
    W_est: np.ndarray,
    threshold: float = 0.3,
    compute_sid: bool = True
) -> dict:
    """
    Função principal (wrapper) que executa todas as métricas de avaliação de uma só vez.
    
    Parâmetros:
        W_true: Matriz de pesos ou adjacência verdadeira (d x d).
        W_est: Matriz de pesos estimada pelo algoritmo (d x d).
        threshold: Limiar para binarizar W_est (padrão 0.3 no NOTEARS/GOLEM).
        compute_sid: Se True, calcula o SID (exige que B_est seja um DAG).
    """
    B_true = (W_true != 0).astype(int)
    np.fill_diagonal(B_true, 0)
    
    B_est = threshold_matrix(W_est, threshold=threshold)
    valid_dag = is_dag(B_est)
    
    results = {
        "is_DAG": valid_dag,
        "SHD": structural_hamming_distance(B_true, B_est),
        "nnz_true": int(np.sum(B_true)),
        "nnz_est": int(np.sum(B_est)),
    }
    
    if compute_sid:
        if valid_dag:
            results["SID"] = structural_intervention_distance(B_true, B_est)
        else:
            results["SID"] = None  # SID não é definido para grafos com ciclos
            
    results.update(classification_metrics(B_true, B_est))
    results.update(skeleton_metrics(B_true, B_est))
    results.update(weight_error_metrics(W_true, W_est))
    
    return results


# ==========================================
# Exemplo de uso integrado ao seu projeto
# ==========================================
if __name__ == "__main__":
    # Exemplo simulado com 5 nós
    W_true = np.array([
        [0.0, 0.8, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.2, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, -0.9],
        [0.0, 0.0, 0.0, 0.0, 0.7],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    
    # Estimativa com um pequeno ruído e 1 aresta invertida (3 -> 1 em vez de 1 -> 3)
    W_est = np.array([
        [0.0, 0.75, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.15, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -0.85],
        [0.0, 0.45, 0.0, 0.0, 0.68],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    
    metrics = evaluate_causal_discovery(W_true, W_est, threshold=0.3)
    
    for k, v in metrics.items():
        print(f"{k:18s}: {v}")