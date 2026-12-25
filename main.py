from collections import Counter
from typing import Literal, Optional

import cirq
import numpy as np
import pennylane as qml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

SHOTS = 1024
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

class Gate(BaseModel):
    type: Literal["H", "X", "CNOT"]
    target: int
    control: Optional[int] = None
    step: int

class Circuit(BaseModel):
    qubits: int = Field(ge=2, le=3)
    gates: list[Gate] = Field(max_length=18)

def run_qiskit(n, gates):
    qc = QuantumCircuit(n)
    for g in gates:
        if g.type == "H": qc.h(g.target)
        elif g.type == "X": qc.x(g.target)
        else: qc.cx(g.control, g.target)
    amps = Statevector(qc).data
    # [::-1] puts q0 on the left
    state = [{"bits": format(i, f"0{n}b")[::-1],
              "re": float(a.real), "im": float(a.imag)}
             for i, a in enumerate(amps) if abs(a) > 1e-9]
    qc.measure_all()
    counts = AerSimulator().run(qc, shots=SHOTS).result().get_counts()
    return {k[::-1]: v for k, v in counts.items()}, state

def run_cirq(n, gates):
    q = cirq.LineQubit.range(n)
    ops = []
    for g in gates:
        if g.type == "H": ops.append(cirq.H(q[g.target]))
        elif g.type == "X": ops.append(cirq.X(q[g.target]))
        else: ops.append(cirq.CNOT(q[g.control], q[g.target]))
    ops.append(cirq.measure(*q, key="m"))
    result = cirq.Simulator().run(cirq.Circuit(ops), repetitions=SHOTS)
    return dict(Counter("".join(str(int(b)) for b in row)
                        for row in result.measurements["m"]))

def run_pennylane(n, gates):
    def circuit():
        for g in gates:
            if g.type == "H": qml.Hadamard(wires=g.target)
            elif g.type == "X": qml.PauliX(wires=g.target)
            else: qml.CNOT(wires=[g.control, g.target])
        return qml.probs(wires=range(n))
    probs = np.asarray(qml.QNode(circuit, qml.device("default.qubit", wires=n))(), dtype=float)
    samples = np.random.default_rng().multinomial(SHOTS, probs / probs.sum())
    return {format(i, f"0{n}b"): int(c) for i, c in enumerate(samples) if c}

@app.get("/")
def home():
    return {"status": "ok"}

@app.post("/run")
def run(c: Circuit):
    for g in c.gates:
        if not 0 <= g.target < c.qubits:
            raise HTTPException(400, "Invalid target qubit")
        if g.type == "CNOT" and (g.control is None or g.control == g.target
                                 or not 0 <= g.control < c.qubits):
            raise HTTPException(400, "Invalid CNOT control qubit")
    gates = sorted(c.gates, key=lambda g: g.step)
    qiskit_counts, state = run_qiskit(c.qubits, gates)
    return {"qiskit": qiskit_counts, "cirq": run_cirq(c.qubits, gates),
            "pennylane": run_pennylane(c.qubits, gates), "state": state}
