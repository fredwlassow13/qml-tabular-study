"""
qml_nitro_encB_brisbane_v6.py — TCC QML | ENCODING B + qu_prep | FakeBrisbane FULL NOISE
==========================================================================================
Versão: v6  (baseada na v5 + análise de custo em 4 níveis)

MUDANÇAS EM RELAÇÃO À v5:
──────────────────────────

  [FIX-C1] Análise de custo em 4 níveis — padronização Pareto AUC × custo
            v5 registrava apenas tempos. v6 adiciona quatro métricas de custo
            por fold, alinhadas com a metodologia do TCC:

            NÍVEL 1 — Custo Real Observado (E = t × P_TDP)
              cost_real_joules = time_total_fold_sec × CPU_TDP_WATTS
              Onde P_TDP = 45 W (Intel Core i5-10300H, TDP oficial Intel).
              time_total_fold_sec = time_preprocess + time_train +
                                    time_train_inference + time_predict
              Referência: consumo térmico projetado, amplamente usado em
              papers de comparação clássico × quântico (Schuld et al., 2019;
              Benedetti et al., 2019).

            NÍVEL 2a — Quantum Inference Cost (circuit_calls × SHOTS)
              cost_quantum_circuit_shots = circuit_calls_inference × SHOTS
              circuit_calls_inference = n_train + n_test
              Comparável entre SVM (0), VQC e QKernel (O(n²)).
              Mede o custo de USAR o modelo — forward pass de inferência.
              SHOTS = 512 (limite prático para QKernel O(n²) em simulação local).

            NÍVEL 2b — Quantum Training Cost (apenas VQC)
              cost_quantum_training = EPOCHS × BATCH × (2 × N_params + 1) × SHOTS
              N_params = N_LAYERS × N_QUBITS × 3 = 24
              O fator (2 × N_params + 1): parameter-shift rule requer 2
              avaliações por parâmetro para o gradiente + 1 forward pass de custo.
              (Schuld et al. 2019 — evaluating analytic gradients on quantum hardware)
              SVM = 0 (solução analítica), QKernel = 0 (sem gradiente).
              Este campo é exclusivo do VQC — declarar no TCC.

            NÍVEL 3 — Structural Quantum Complexity (circuit volume)
              cost_theoretical_volume = circuit_calls_inference × depth × N_QUBITS
              Proxy de circuit volume (Nielsen & Chuang, 2010; Cerezo et al., 2021).
              O produto calls × depth × qubits é proporcional ao volume total de
              decoerência acumulada — quanto maior, mais o ruído NISQ degrada o
              resultado. Agnóstico de shots — mede complexidade estrutural pura.
              SVM = 0 (sem circuito), QKernel usa suas próprias calls × depth.

  [FIX-C2] time_total_fold_sec adicionado
            Soma de time_preprocess + time_train + time_train_inference +
            time_predict por fold. Base para o custo real (E = t × P_TDP).
            time_train_inference separado de time_predict (escala com n_train).

  [FIX-C3] Log-normalização dos 4 campos de custo para análise Pareto
            Os custos têm escalas com distribuição assimétrica:
              cost_quantum_training       : dominante no VQC (O(epochs×batch×params))
              cost_quantum_circuit_shots  : O(n²) para QKernel → explode sem log
              cost_real_joules            : depende de hardware e paralelismo
              cost_theoretical_volume     : quase linear
            Normalização min-max direta "achataria" diferenças reais.
            Solução: log-normalização antes do min-max (Géron, 2019):
              custo' = log(1 + custo)     [np.log1p — estável em custo=0]
              custo_norm = (custo' - min) / (max - min)
            Campos gerados: cost_*_log_norm (calculados sobre todos os folds
            ao final do pipeline — valores brutos preservados).

MUDANÇAS MANTIDAS DE v5:
─────────────────────────
  [FIX-7]  train_acc com mesmo threshold do teste (Youden's J)
  [FIX-8]  train_auc adicionado
  [FIX-9]  score_std — diagnóstico de colapso de observable
  [FIX-10] Best-weights tracking com early stopping suave
  [FIX-11] Cronometragem completa com perf_counter()

Referências:
  - Pérez-Salinas et al. (2020). Data re-uploading. Quantum, 4, 226.
  - Cerezo et al. (2021). Variational quantum algorithms. Nature Rev. Physics.
  - Schuld & Petruccione (2021). Machine Learning with Quantum Computers.
  - Schuld et al. (2019). Evaluating analytic gradients on quantum hardware. PRA.
  - Nielsen & Chuang (2010). Quantum Computation and Quantum Information.
  - Krantz et al. (2019). Quantum Engineer's Guide. Applied Physics Reviews.
  - Fawcett (2006). An introduction to ROC analysis. Pattern Recognition Letters.
  - Youden (1950). Index for rating diagnostic tests. Cancer, 3(1).
  - Géron (2019). Hands-On Machine Learning, 2nd ed. O'Reilly.

Uso:
  python3 qml_nitro_encB_brisbane_v6.py
"""

import hashlib, json, sys, time, uuid
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

try:
    import pennylane as qml
    from pennylane import numpy as pnp
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False
    print("[WARN] PennyLane não instalado — VQC não disponível.")

try:
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane
    BRISBANE_AVAILABLE = True
except ImportError:
    BRISBANE_AVAILABLE = False
    print("[WARN] qiskit / qiskit-aer não instalados — noise model indisponível.")


# ── Configurações ──────────────────────────────────────────────────────────────
MACHINE     = "nitro"
N_QUBITS    = 4
N_LAYERS    = 2
EPOCHS      = 100
LR          = 0.05
ENCODING    = "encB"
PREP        = "qu_prep"
SHOTS       = 512
NOISE_TAG   = "fake_brisbane_full_v6"
ALGORITHM = "VQC"
MAX_WORKERS = 3
CV_FOLDS    = 5

# [FIX-C1] Parâmetros de custo — declarar no capítulo de Metodologia do TCC
# P_TDP: Intel Core i5-10300H, TDP oficial Intel série H = 45 W
# Fórmula: E = t × P_TDP  (energia em Joules = segundos × Watts)
CPU_TDP_WATTS = 45.0

# N_params: parâmetros variacionais do circuito
# Rot(φ,θ,ω) por qubit por layer → 3 params × N_QUBITS × N_LAYERS
N_PARAMS = N_LAYERS * N_QUBITS * 3   # = 24

# Controla calibração de threshold via Youden's J sobre scores de treino.
CALIBRATE_THRESHOLD = True

DATASETS = {
    "iris":          lambda: load_iris(return_X_y=True),
    "wine":          lambda: load_wine(return_X_y=True),
    "breast_cancer": lambda: load_breast_cancer(return_X_y=True),
}


# ── Seed determinística ────────────────────────────────────────────────────────

def make_seed(ds_name: str, fold: int) -> int:
    key = f"{ds_name}|{ALGORITHM}|{NOISE_TAG}|{fold}"
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_dataset(name: str):
    X, y = DATASETS[name]()
    X, y = np.array(X), np.array(y)
    if len(np.unique(y)) > 2:
        mask = np.isin(y, [0, 1])
        X, y = X[mask], y[mask]
        y    = (y == 1).astype(int)
    return X, y


# ── Pré-processamento ─────────────────────────────────────────────────────────

def preprocess(X_train, X_test, y_train):
    """
    Pipeline: StandardScaler → SelectKBest(f_classif, k=N_QUBITS) → MinMaxScaler([0, π])
    Fit EXCLUSIVAMENTE no treino — sem data leakage.
    """
    std = StandardScaler()
    X_train = std.fit_transform(X_train)
    X_test  = std.transform(X_test)

    if X_train.shape[1] > N_QUBITS:
        selector = SelectKBest(f_classif, k=N_QUBITS)
        X_train  = selector.fit_transform(X_train, y_train)
        X_test   = selector.transform(X_test)

    mms     = MinMaxScaler(feature_range=(0, np.pi))
    X_train = mms.fit_transform(X_train)
    X_test  = mms.transform(X_test)
    return X_train, X_test


# ── Log-normalização dos custos — [FIX-C3] ───────────────────────────────────

def compute_log_normalized_costs(results: list) -> list:
    """
    Log-normalização dos 4 campos de custo para análise Pareto.

    [FIX-C3] Necessário porque as escalas são heterogêneas e assimétricas:
      - cost_quantum_training       : dominante no VQC, O(epochs×batch×params)
      - cost_quantum_circuit_shots  : O(n²) para QKernel → explode sem log
      - cost_real_joules            : depende de hardware e paralelismo
      - cost_theoretical_volume     : quase linear

    Fórmula (Géron, 2019):
      custo'     = log(1 + custo)          np.log1p — estável quando custo=0
      custo_norm = (custo' - min) / (max - min)

    Caso min == max: custo_norm = 0.0 para todos — sem divisão por zero.

    IMPORTANTE: normalização aplicada sobre TODOS os folds do pipeline
    (não por fold isolado). Para análise Pareto inter-modelos, combinar
    os resultados do SVM, VQC e QKernel antes de normalizar.
    """
    cost_keys = [
        "cost_real_joules",
        "cost_quantum_circuit_shots",
        "cost_quantum_training",
        "cost_theoretical_volume",
    ]
    for key in cost_keys:
        raw      = np.array([r.get(key, 0) or 0 for r in results], dtype=float)
        log_vals = np.log1p(raw)
        mn, mx   = log_vals.min(), log_vals.max()
        norm     = (
            np.zeros_like(log_vals)
            if mx == mn
            else (log_vals - mn) / (mx - mn)
        )
        for r, v in zip(results, norm):
            r[f"{key}_log_norm"] = round(float(v), 6)
    return results


# ── Noise model ───────────────────────────────────────────────────────────────

def _parse_gate_length_ns(raw_value: float) -> float:
    if raw_value < 1e-6:
        return round(raw_value * 1e9, 3)
    else:
        return round(raw_value, 3)


def build_noise_model():
    backend     = FakeBrisbane()
    noise_model = NoiseModel.from_backend(
        backend,
        thermal_relaxation=True,
        gate_error=True,
        readout_error=True,
        temperature=0,
    )

    props = backend.properties()
    backend_info = {
        "backend_name":   "FakeBrisbane",
        "noise_tag":      NOISE_TAG,
        "n_qubits_total": 127,
        "qubits_used":    N_QUBITS,
        "noise_channels": {
            "thermal_relaxation": True,
            "gate_error":         True,
            "readout_error":      True,
            "temperature_K":      0,
        },
    }

    if props:
        t1_t2 = {}
        for i in range(N_QUBITS):
            qp = props.qubit_property(i)
            t1 = qp.get("T1", (None, None))[0]
            t2 = qp.get("T2", (None, None))[0]
            t1_t2[f"q{i}"] = {
                "T1_us": round(t1 * 1e6, 2) if t1 else None,
                "T2_us": round(t2 * 1e6, 2) if t2 else None,
            }
        backend_info["T1_T2_us"] = t1_t2

        gate_errors = {}
        for gate in props.gates:
            if all(q < N_QUBITS for q in gate.qubits):
                for param in gate.parameters:
                    if param.name == "gate_error":
                        key = f"{gate.gate}_q{'_'.join(str(q) for q in gate.qubits)}"
                        gate_errors[key] = round(float(param.value), 8)
        backend_info["gate_errors_used_qubits"] = gate_errors

        gate_times = {}
        for gate in props.gates:
            if all(q < N_QUBITS for q in gate.qubits):
                for param in gate.parameters:
                    if param.name == "gate_length":
                        key = f"{gate.gate}_q{'_'.join(str(q) for q in gate.qubits)}"
                        gate_times[key] = _parse_gate_length_ns(float(param.value))
        backend_info["gate_times_ns"] = gate_times

        readout = {}
        for i in range(N_QUBITS):
            qp = props.qubit_property(i)
            p01 = qp.get("prob_meas0_prep1", (None, None))[0]
            p10 = qp.get("prob_meas1_prep0", (None, None))[0]
            readout[f"q{i}"] = {
                "p(0|1)": round(p01, 6) if p01 else None,
                "p(1|0)": round(p10, 6) if p10 else None,
            }
        backend_info["readout_errors"] = readout

    return noise_model, backend_info


# ── Métricas do circuito ──────────────────────────────────────────────────────

def get_circuit_metrics(circuit_fn, x_sample, weights) -> dict:
    try:
        specs = qml.specs(circuit_fn)(
            np.array(x_sample, dtype=np.float64), weights
        )
        if hasattr(specs, "resources"):
            res = specs.resources
            return {"circuit_depth": int(res.depth),
                    "gate_counts": {k: int(v) for k, v in res.gate_types.items()}}
        elif isinstance(specs, dict):
            res = specs.get("resources", None)
            if res and hasattr(res, "depth"):
                return {"circuit_depth": int(res.depth),
                        "gate_counts": {k: int(v) for k, v in res.gate_types.items()}}
        return {"circuit_depth": None, "gate_counts": {}}
    except Exception as e:
        return {"circuit_depth": None, "gate_counts": {}, "specs_error": str(e)}


# ── Circuito ──────────────────────────────────────────────────────────────────

def _build_circuit_brisbane(noise_model):
    """
    Encoding B (re-upload, Pérez-Salinas et al. 2020):
      RX(x) RZ(x) repetido por layer → dados re-injetados a cada camada.
      Maior expressividade vs origB, maior profundidade, maior circuit volume.
    Observable: ⟨Z₀⟩ ∈ [-1, +1].
    diff_method="parameter-shift" — requerido para shots finitos.
    """
    dev = qml.device("qiskit.aer", wires=N_QUBITS, noise_model=noise_model, shots=SHOTS)
    print("  [device] qiskit.aer + FakeBrisbane FULL noise ✅", flush=True)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(x, weights):
        for layer in range(N_LAYERS):
            for i in range(N_QUBITS):
                qml.RX(x[i % len(x)], wires=i)
                qml.RZ(x[(i + 1) % len(x)], wires=i)
            for i in range(N_QUBITS - 1):
                qml.CNOT(wires=[i, i + 1])
            for i in range(N_QUBITS):
                qml.Rot(weights[layer, i, 0],
                        weights[layer, i, 1],
                        weights[layer, i, 2], wires=i)
        return qml.expval(qml.PauliZ(0))

    return circuit


# ── Threshold calibrado (Youden's J) ─────────────────────────────────────────

def _find_optimal_threshold(train_scores: np.ndarray, y_train: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_train, train_scores)
    j_scores = tpr - fpr
    best_idx  = int(np.argmax(j_scores))
    return float(thresholds[best_idx])


# ── VQC ───────────────────────────────────────────────────────────────────────

def run_quantum_brisbane(X_train, X_test, y_train, y_test,
                         noise_model, seed: int) -> dict:
    if not PENNYLANE_AVAILABLE:
        return {"accuracy": None, "f1": None, "error": "PennyLane indisponível"}
    if not BRISBANE_AVAILABLE:
        return {"accuracy": None, "f1": None, "error": "qiskit-aer indisponível"}

    circuit = _build_circuit_brisbane(noise_model)

    rng = np.random.default_rng(seed)
    weights = pnp.array(
        rng.uniform(0, 2 * np.pi, size=(N_LAYERS, N_QUBITS, 3)),
        requires_grad=True,
    )
    weights_before = np.array(weights).copy()

    circ_metrics = get_circuit_metrics(circuit, X_train[0], weights)
    circuit_depth = circ_metrics.get("circuit_depth") or 0

    y_pm  = np.where(y_train == 1, 1.0, -1.0)
    BATCH = min(32, len(X_train))

    def cost(w, X_s, y_s):
        preds = pnp.stack([circuit(np.array(x, dtype=np.float64), w) for x in X_s])
        return pnp.mean((preds - y_s) ** 2)

    opt = qml.AdamOptimizer(stepsize=LR)
    t_train = time.perf_counter()
    cost_history = []

    best_cost    = float("inf")
    best_weights = np.array(weights).copy()
    recent_costs = []

    for epoch in range(1, EPOCHS + 1):
        idx = rng.choice(len(X_train), BATCH, replace=False)
        X_s = np.array(X_train[idx], dtype=np.float64)
        y_s = np.array(y_pm[idx],    dtype=np.float64)

        weights, cost_val = opt.step_and_cost(lambda w: cost(w, X_s, y_s), weights)
        cost_float = float(cost_val)
        recent_costs.append(cost_float)

        if epoch % 5 == 0:
            smoothed = float(np.mean(recent_costs))
            cost_history.append(round(smoothed, 6))
            recent_costs = []
            if smoothed < best_cost:
                best_cost    = smoothed
                best_weights = np.array(weights).copy()
            print(f"    epoch {epoch:>3}/{EPOCHS}  cost_smooth={smoothed:.4f}  "
                  f"best={best_cost:.4f}", flush=True)

    time_train = time.perf_counter() - t_train
    weights_after   = best_weights.copy()
    weights_changed = not np.allclose(weights_before, weights_after)
    delta           = float(np.abs(weights_after - weights_before).mean())

    weights_final = pnp.array(best_weights, requires_grad=False)

    # Inferência de treino (para threshold + train metrics)
    t_train_infer = time.perf_counter()
    train_raw = np.array([
        float(circuit(np.array(x, dtype=np.float64), weights_final))
        for x in X_train
    ])
    time_train_inference_sec = time.perf_counter() - t_train_infer

    try:
        train_auc = float(roc_auc_score(y_train, train_raw))
    except ValueError:
        train_auc = None

    if CALIBRATE_THRESHOLD:
        threshold = _find_optimal_threshold(train_raw, y_train)
        print(f"    threshold_youden={threshold:.4f}", flush=True)
    else:
        threshold = 0.0

    train_pred = (train_raw > threshold).astype(int)
    train_acc  = float(accuracy_score(y_train, train_pred))
    train_loss = float(np.mean((train_raw - y_pm) ** 2))

    # Inferência de teste
    t_pred = time.perf_counter()
    raw    = np.array([
        float(circuit(np.array(x, dtype=np.float64), weights_final))
        for x in X_test
    ])
    time_predict = time.perf_counter() - t_pred

    y_pred = (raw > threshold).astype(int)

    score_std_test  = float(np.std(raw))
    score_std_train = float(np.std(train_raw))
    sigmoid_score_class1 = (1.0 / (1.0 + np.exp(-raw))).tolist()

    try:
        auc = float(roc_auc_score(y_test, raw))
    except ValueError:
        auc = None

    # ── [FIX-C1] Cálculo dos 4 níveis de custo ───────────────────────────────

    n_train = len(X_train)
    n_test  = len(X_test)

    # Nível 1 — Custo Real: E = time_total_fold × P_TDP
    # time_total inclui todos os timers do fold exceto preprocess
    # (preprocess é adicionado em run_experiment via time_prep)
    # O campo final time_total_fold_sec é montado em run_experiment()
    # com time_prep incluído. Aqui retornamos os componentes.

    # Nível 2a — Quantum Inference Cost: circuit_calls_inference × SHOTS
    # circuit_calls_inference = n_train (threshold calibration) + n_test
    # Comparável entre modelos: SVM=0, VQC=n_train+n_test, QKernel=n²/2
    circuit_calls_inference = n_train + n_test
    cost_quantum_circuit_shots = circuit_calls_inference * SHOTS

    # Nível 2b — Quantum Training Cost (exclusivo VQC)
    # parameter-shift rule: 2 avaliações/parâmetro + 1 forward pass de custo
    # por step de otimização. (Schuld et al. 2019)
    # EPOCHS × BATCH steps × (2 × N_params + 1) circuitos × SHOTS
    cost_quantum_training = EPOCHS * BATCH * (2 * N_PARAMS + 1) * SHOTS

    # Nível 3 — Structural Quantum Complexity (circuit volume)
    # Proxy de circuit volume (Nielsen & Chuang, 2010; Cerezo et al., 2021)
    # Agnóstico de shots — mede complexidade estrutural do circuito
    # Usa circuit_calls_inference (forward passes observáveis)
    cost_theoretical_volume = (
        circuit_calls_inference * circuit_depth * N_QUBITS
        if circuit_depth > 0 else 0
    )

    return {
        "accuracy":              float(accuracy_score(y_test, y_pred)),
        "f1":                    float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "auc":                   auc,
        "threshold_used":        float(threshold),
        "threshold_calibrated":  CALIBRATE_THRESHOLD,
        "batch_size":            BATCH,
        # ── métricas de treino [FIX-7, FIX-8] ──────────────────────────────
        "train_accuracy":        train_acc,
        "train_auc":             train_auc,
        "train_loss_best":       train_loss,
        # ── diagnóstico de convergência e colapso [FIX-9, FIX-10] ──────────
        "cost_history":          cost_history,
        "best_cost_smoothed":    round(best_cost, 6),
        "score_std_test":        round(score_std_test, 6),
        "score_std_train":       round(score_std_train, 6),
        # ── predições e scores ───────────────────────────────────────────────
        "y_test":                y_test.tolist(),
        "y_pred":                y_pred.tolist(),
        "sigmoid_score_class1":  sigmoid_score_class1,
        "decision_scores":       raw.tolist(),
        # ── diagnóstico de pesos ─────────────────────────────────────────────
        "weights_changed":       weights_changed,
        "weights_delta_mean":    delta,
        "used_best_weights":     True,
        # ── tempos [FIX-11] ──────────────────────────────────────────────────
        "time_train_sec":              round(time_train, 4),
        "time_predict_sec":            round(time_predict, 4),
        "time_train_inference_sec":    round(time_train_inference_sec, 4),
        # ── [FIX-C1] custos brutos (log_norm calculado ao final do pipeline) ─
        # Nível 1: cost_real_joules montado em run_experiment() com time_prep
        "circuit_calls_inference":     circuit_calls_inference,
        "cost_quantum_circuit_shots":  cost_quantum_circuit_shots,   # Nível 2a
        "cost_quantum_training":       cost_quantum_training,         # Nível 2b
        "cost_theoretical_volume":     cost_theoretical_volume,       # Nível 3
        # ── métricas do circuito ─────────────────────────────────────────────
        **circ_metrics,
    }


# ── Print de metadados do backend ─────────────────────────────────────────────

def _print_backend_info() -> None:
    _, backend_info = build_noise_model()
    print("✅ Noise model FakeBrisbane FULL carregado (v6)")
    print(f"   Canais: {backend_info['noise_channels']}")
    print(f"   CALIBRATE_THRESHOLD = {CALIBRATE_THRESHOLD}")
    print(f"   CPU_TDP_WATTS = {CPU_TDP_WATTS}W (Intel Core i5-10300H, TDP oficial)")
    print(f"   SHOTS = {SHOTS} | N_PARAMS = {N_PARAMS}")
    print(f"   cost_quantum_training/fold = EPOCHS×BATCH×(2×{N_PARAMS}+1)×{SHOTS}")
    if "T1_T2_us" in backend_info:
        print(f"   T1/T2 (q0–q3): {backend_info['T1_T2_us']}")
    if "gate_times_ns" in backend_info:
        sample = dict(list(backend_info["gate_times_ns"].items())[:4])
        print(f"   Gate times ns (amostra): {sample}")


# ── Orquestrador ──────────────────────────────────────────────────────────────

def run_experiment(ds_name, fold, tr, te) -> dict:
    seed = make_seed(ds_name, ALGORITHM, fold)

    X, y = load_dataset(ds_name)
    X_train = X[np.array(tr)]
    X_test  = X[np.array(te)]
    y_train = y[np.array(tr)]
    y_test  = y[np.array(te)]

    t_prep = time.perf_counter()
    X_train, X_test = preprocess(X_train, X_test, y_train)
    time_prep = time.perf_counter() - t_prep

    noise_model, backend_info_local = build_noise_model()

    t0 = time.perf_counter()
    try:
        metrics = run_quantum_brisbane(
            X_train, X_test, y_train, y_test, noise_model, seed
        )
        metrics["error"] = None
    except Exception as exc:
        metrics = {
            "accuracy": None, "f1": None, "auc": None,
            "train_accuracy": None, "train_auc": None,
            "time_train_sec": None, "time_predict_sec": None,
            "time_train_inference_sec": None,
            "circuit_calls_inference": None,
            "cost_quantum_circuit_shots": None,
            "cost_quantum_training": None,
            "cost_theoretical_volume": None,
            "error": str(exc),
        }
        print(f"[ERRO] {ds_name}/fold={fold}: {exc}", file=sys.stderr, flush=True)

    # [FIX-C2] time_total_fold_sec — base para custo real
    # Inclui todos os timers do fold: prep + train + train_inference + predict
    time_total_fold = (
        time_prep
        + (metrics.get("time_train_sec")            or 0)
        + (metrics.get("time_train_inference_sec")  or 0)
        + (metrics.get("time_predict_sec")          or 0)
    )

    # [FIX-C1] Nível 1 — Custo Real: E = time_total_fold × P_TDP
    # P_TDP = CPU_TDP_WATTS = 45 W (Intel Core i5-10300H, TDP oficial)
    cost_real_joules = round(time_total_fold * CPU_TDP_WATTS, 6)

    return {
        "experiment_id":        str(uuid.uuid4())[:8],
        "machine":              MACHINE,
        "encoding":             ENCODING,
        "prep":                 PREP,
        "noise_type":           NOISE_TAG,
        "noise_level":          None,
        "backend_info":         backend_info_local,
        "n_qubits":             N_QUBITS,
        "n_layers":             N_LAYERS,
        "n_params":             N_PARAMS,
        "epochs":               EPOCHS,
        "shots":                SHOTS,
        # [FIX-C1] rastreabilidade metodológica
        "cpu_tdp_watts":        CPU_TDP_WATTS,
        "seed":                 seed,
        "timestamp":            datetime.now().isoformat(),
        "dataset":              ds_name,
        "algorithm":            "VQC",
        "algo_type":            "quantum",
        "fold":                 fold,
        "elapsed_sec":          round(time.perf_counter() - t0, 3),
        "time_preprocess_sec":  round(time_prep, 4),
        "n_train_used":         len(X_train),
        "n_test_used":          len(X_test),
        "calibrate_threshold":  CALIBRATE_THRESHOLD,
        # [FIX-C2] tempo total do fold
        "time_total_fold_sec":  round(time_total_fold, 6),
        # [FIX-C1] Nível 1 — custo real
        "cost_real_joules":     cost_real_joules,
        **metrics,
    }


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline():
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if not BRISBANE_AVAILABLE:
        print("❌ Instale: pip install qiskit qiskit-aer qiskit-ibm-runtime")
        sys.exit(1)

    _print_backend_info()

    tasks = []
    for ds_name in DATASETS:
        X, y = load_dataset(ds_name)
        skf  = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
        for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
            tasks.append((ds_name, fold_idx, tr.tolist(), te.tolist()))

    total = len(tasks)
    print(f"\n🚀 {MACHINE} | {ENCODING} | {PREP} | noise={NOISE_TAG}")
    print(f"   {total} experimentos | workers={MAX_WORKERS}")
    print(f"   Custo real: E = t × P_TDP | P_TDP={CPU_TDP_WATTS}W")
    print(f"   Custo Q inferência: (n_train+n_test) × {SHOTS} shots")
    print(f"   Custo Q treino: {EPOCHS}×BATCH×(2×{N_PARAMS}+1)×{SHOTS}")
    print(f"   Custo teórico: calls × depth × {N_QUBITS} qubits")
    print(f"   Estimativa: ~{total * 3.1:.0f}h (baseado em ~3.1h/fold)\n")

    all_results = []
    done        = 0
    t_pipeline  = time.time()

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(run_experiment, *task): task for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            all_results.append(result)
            done += 1
            acc      = f"{result['accuracy']:.4f}"      if result.get("accuracy")      is not None else "ERRO"
            tr_acc   = f"{result.get('train_accuracy', 0):.4f}" if result.get("train_accuracy") is not None else "?"
            tr_auc   = f"{result.get('train_auc', 0):.4f}"     if result.get("train_auc")     is not None else "?"
            sc_std   = f"{result.get('score_std_test', 0):.3f}"
            thr      = f"{result.get('threshold_used', 0):.3f}"
            depth    = result.get("circuit_depth", "?")
            cost_j   = f"{result.get('cost_real_joules', 0):.1f}J"
            cost_q   = result.get("cost_quantum_circuit_shots", 0)
            cost_tr  = result.get("cost_quantum_training", 0)
            collapse = " ⚠️ COLAPSO" if result.get("score_std_test", 1.0) < 0.1 else ""
            print(
                f"[{done:>3}/{total}] {result['dataset']:<14} fold={result['fold']} "
                f"acc={acc} (train={tr_acc}) auc_tr={tr_auc} "
                f"thr={thr} std={sc_std}{collapse} depth={depth} "
                f"E={cost_j} Q_inf={cost_q} Q_train={cost_tr} "
                f"t_total={result.get('time_total_fold_sec','?')}s "
                f"elapsed={result['elapsed_sec']}s "
                f"pipeline={( time.time()-t_pipeline)/3600:.2f}h",
                flush=True,
            )

    # [FIX-C3] Log-normalização global — aplicada após todos os folds
    all_results = compute_log_normalized_costs(all_results)

    _print_summary(all_results)

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = results_dir / f"results_{MACHINE}_{ENCODING}_{PREP}_{NOISE_TAG}_{ts}.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Salvo em: {out}")
    print(f"   Tempo total: {(time.time()-t_pipeline)/3600:.2f}h")
    print(f"   Resultados: {len(all_results)} experimentos")


def _print_summary(results: list):
    """Resumo diagnóstico completo ao final do pipeline."""
    print("\n" + "="*70)
    print("RESUMO DIAGNÓSTICO — v6 (5-fold CV)")
    print("="*70)

    for ds in DATASETS:
        subset = [r for r in results if r.get("dataset") == ds
                  and r.get("accuracy") is not None]
        if not subset:
            continue

        accs    = [r["accuracy"]           for r in subset]
        aucs    = [r["auc"]                for r in subset if r.get("auc")           is not None]
        tatrs   = [r["train_accuracy"]     for r in subset if r.get("train_accuracy") is not None]
        taucs   = [r["train_auc"]          for r in subset if r.get("train_auc")     is not None]
        stds    = [r["score_std_test"]     for r in subset if r.get("score_std_test") is not None]
        c_real  = [r["cost_real_joules"]   for r in subset if r.get("cost_real_joules") is not None]
        c_qinf  = [r["cost_quantum_circuit_shots"] for r in subset if r.get("cost_quantum_circuit_shots") is not None]
        c_qtr   = [r["cost_quantum_training"]      for r in subset if r.get("cost_quantum_training")      is not None]
        c_vol   = [r["cost_theoretical_volume"]    for r in subset if r.get("cost_theoretical_volume")    is not None]

        times_train     = [r["time_train_sec"]           for r in subset if r.get("time_train_sec")           is not None]
        times_pred      = [r["time_predict_sec"]         for r in subset if r.get("time_predict_sec")         is not None]
        times_train_inf = [r["time_train_inference_sec"] for r in subset if r.get("time_train_inference_sec") is not None]

        gap_acc = np.mean(tatrs) - np.mean(accs) if tatrs else None
        gap_auc = np.mean(taucs) - np.mean(aucs) if taucs and aucs else None

        print(f"\n{ds}:")
        print(f"  ACC  test : {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        if tatrs:
            flag = " ⚠️ overfit?" if gap_acc and gap_acc > 0.1 else " ✅"
            print(f"  ACC  train: {np.mean(tatrs):.4f} ± {np.std(tatrs):.4f}  gap={gap_acc:+.4f}{flag}")
        if aucs:
            print(f"  AUC  test : {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        if taucs:
            print(f"  AUC  train: {np.mean(taucs):.4f}  gap={gap_auc:+.4f}" if gap_auc is not None else "  AUC  train: n/a")
        if stds:
            min_std = min(stds)
            print(f"  score_std : min={min_std:.4f}  mean={np.mean(stds):.4f}"
                  + (" ⚠️ COLAPSO?" if min_std < 0.1 else " ✅ saudável"))
        if times_train:
            print(f"  t_train   : {np.mean(times_train):.1f}s ± {np.std(times_train):.1f}s")
        if times_train_inf:
            print(f"  t_tr_inf  : {np.mean(times_train_inf):.1f}s ± {np.std(times_train_inf):.1f}s")
        if times_pred:
            print(f"  t_pred    : {np.mean(times_pred):.1f}s ± {np.std(times_pred):.1f}s")

        # [FIX-C1] Resumo de custos
        print(f"\n  ── Custos (médias por fold) ──")
        if c_real:
            print(f"  E_real     : {np.mean(c_real):.2f}J ± {np.std(c_real):.2f}J  [P_TDP={CPU_TDP_WATTS}W]")
        if c_qinf:
            print(f"  Q_inf      : {np.mean(c_qinf):.0f} circuit×shots  [(n_train+n_test)×{SHOTS}]")
        if c_qtr:
            print(f"  Q_train    : {np.mean(c_qtr):.0f} circuit×shots  [epochs×batch×(2×{N_PARAMS}+1)×{SHOTS}]")
        if c_vol:
            print(f"  Vol_teórico: {np.mean(c_vol):.0f} calls×depth×qubits")

    # [FIX-C3] Resumo Pareto — custos log-normalizados
    print("\n── Custos log-normalizados (base Pareto AUC × custo) ────────────")
    print(f"  {'Dataset':<14} {'AUC':>6}  {'Cost_Real':>10}  {'Cost_Qinf':>10}  {'Cost_Qtrain':>12}  {'Cost_Vol':>10}")
    print(f"  {'':─<14} {'':─>6}  {'(log-norm)':>10}  {'(log-norm)':>10}  {'(log-norm)':>12}  {'(log-norm)':>10}")
    for ds in DATASETS:
        subset = [r for r in results if r.get("dataset") == ds and r.get("auc") is not None]
        if not subset:
            continue
        print(
            f"  {ds:<14} "
            f"{np.mean([r['auc'] for r in subset]):>6.4f}  "
            f"{np.mean([r['cost_real_joules_log_norm'] for r in subset]):>10.4f}  "
            f"{np.mean([r['cost_quantum_circuit_shots_log_norm'] for r in subset]):>10.4f}  "
            f"{np.mean([r['cost_quantum_training_log_norm'] for r in subset]):>12.4f}  "
            f"{np.mean([r['cost_theoretical_volume_log_norm'] for r in subset]):>10.4f}"
        )
    print(f"\n  Nota: log-norm calculada sobre todos os folds deste pipeline.")
    print(f"        Para Pareto inter-modelos, combinar com SVM e QKernel antes de normalizar.")

    print("\nTabela diagnóstica (train_acc / test_acc / train_auc / test_auc):")
    print("  ↑ ↑ ↑ ↑ → aprendizado real")
    print("  ↑ ↓ ↑ ↓ → overfitting")
    print("  ↓ ↓ ↓ ↓ → não convergiu")
    print("  ↓ ↓ ↑ ↑ → threshold bias (noise deslocou ⟨Z₀⟩)")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    run_pipeline()
