import { useEffect, useState } from "react";

type LabTab = "ode" | "fourier" | "heat";

interface Series {
  label: string;
  color: string;
  x: number[];
  y: number[];
}

function LinePlot({ series, xLabel, yLabel }: { series: Series[]; xLabel: string; yLabel: string }) {
  const width = 680;
  const height = 340;
  const pad = 44;

  const allX = series.flatMap((s) => s.x);
  const allY = series.flatMap((s) => s.y);
  const minX = allX.length ? Math.min(...allX) : 0;
  const maxX = allX.length ? Math.max(...allX) : 1;
  const minY = allY.length ? Math.min(...allY) : 0;
  const maxY = allY.length ? Math.max(...allY) : 1;
  const dx = maxX - minX || 1;
  const dy = maxY - minY || 1;

  const sx = (v: number) => pad + ((v - minX) / dx) * (width - 2 * pad);
  const sy = (v: number) => height - pad - ((v - minY) / dy) * (height - 2 * pad);

  return (
    <svg className="plot" viewBox={`0 0 ${width} ${height}`}>
      <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#334168" />
      <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#334168" />
      {series.map((s) => {
        const pts = s.x.map((xv, i) => `${sx(xv).toFixed(1)},${sy(s.y[i]).toFixed(1)}`).join(" ");
        return (
          <polyline
            key={s.label}
            fill="none"
            stroke={s.color}
            strokeWidth={2.2}
            points={pts}
          />
        );
      })}
      <text x={width / 2} y={height - 10} fill="#93a3c8" fontSize="12" textAnchor="middle">
        {xLabel}
      </text>
      <text
        x={14}
        y={height / 2}
        fill="#93a3c8"
        fontSize="12"
        textAnchor="middle"
        transform={`rotate(-90 14 ${height / 2})`}
      >
        {yLabel}
      </text>
      <g transform={`translate(${width - 170}, 18)`}>
        {series.map((s, idx) => (
          <g key={s.label} transform={`translate(0, ${idx * 18})`}>
            <rect width="12" height="3" y="5" fill={s.color} />
            <text x="18" y="10" fill="#e6ecff" fontSize="11">
              {s.label}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}

export default function App() {
  const [tab, setTab] = useState<LabTab>("ode");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [series, setSeries] = useState<Series[]>([]);
  const [metrics, setMetrics] = useState<Record<string, string | number>>({});

  // ODE state
  const [rhsExpr, setRhsExpr] = useState("-y");
  const [odeMethod, setOdeMethod] = useState("rk4");
  const [t1, setT1] = useState(5);
  const [y0, setY0] = useState("1");

  // Fourier state
  const [fourierExpr, setFourierExpr] = useState("x");
  const [nTerms, setNTerms] = useState(12);

  // Heat state
  const [heatExpr, setHeatExpr] = useState("sin(pi * x)");
  const [alpha, setAlpha] = useState(0.05);
  const [heatMethod, setHeatMethod] = useState("crank_nicolson");
  const [heatMatrix, setHeatMatrix] = useState<{ x: number[]; t: number[]; u: number[][] } | null>(null);
  const [timeIndex, setTimeIndex] = useState(0);

  async function runLab(activeTab: LabTab = tab) {
    setLoading(true);
    setError(null);
    try {
      if (activeTab === "ode") {
        const y0Arr = y0.split(",").map((v) => Number(v.trim()));
        const res = await fetch("/api/ode/solve", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rhs_expr: rhsExpr, t0: 0, t1, y0: y0Arr, method: odeMethod, steps: 120 }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "ODE request failed");
        const colors = ["#4f8cff", "#34d399", "#f59e0b", "#f87171"];
        const out: Series[] = y0Arr.map((_, dim) => ({
          label: `y${dim}(t)`,
          color: colors[dim % colors.length],
          x: data.t,
          y: data.y.map((row: number[]) => row[dim]),
        }));
        setSeries(out);
        setMetrics({ Method: data.method, Steps: data.steps, Evaluations: data.nfev, "Runtime (ms)": data.runtime_ms });
      } else if (activeTab === "fourier") {
        const res = await fetch("/api/fourier/compute", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ expr: fourierExpr, n_terms: nTerms }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Fourier request failed");
        setSeries([
          { label: "Exact f(x)", color: "#93a3c8", x: data.x, y: data.y_exact },
          { label: `Partial Sum (N=${nTerms})`, color: "#4f8cff", x: data.x, y: data.y_approx },
        ]);
        const finalErr = data.l2_errors[data.l2_errors.length - 1];
        setMetrics({ "L2 Error": Number(finalErr).toExponential(3), "a0": Number(data.a0).toFixed(4), "Runtime (ms)": data.runtime_ms });
      } else {
        const res = await fetch("/api/heat/solve", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ initial_expr: heatExpr, alpha, method: heatMethod, nx: 50, nt: 100 }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Heat request failed");
        setHeatMatrix({ x: data.x, t: data.t, u: data.u });
        setTimeIndex(0);
        setSeries([{ label: `u(x, t=${data.t[0].toFixed(2)})`, color: "#f87171", x: data.x, y: data.u[0] }]);
        setMetrics({ Method: data.method, CFL: data.cfl, "Runtime (ms)": data.runtime_ms });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void runLab(tab);
  }, [tab]);

  useEffect(() => {
    if (tab === "heat" && heatMatrix) {
      const idx = Math.min(timeIndex, heatMatrix.t.length - 1);
      setSeries([
        { label: "u(x, 0)", color: "#64748b", x: heatMatrix.x, y: heatMatrix.u[0] },
        { label: `u(x, t=${heatMatrix.t[idx].toFixed(2)})`, color: "#f87171", x: heatMatrix.x, y: heatMatrix.u[idx] },
      ]);
    }
  }, [timeIndex, heatMatrix, tab]);

  return (
    <div className="app-shell">
      <div className="header">
        <div>
          <h1>NumLab</h1>
          <p>Interactive Numerical Methods Visualizer — ODEs, Fourier Series & 1D Heat Equation</p>
        </div>
        <div className="tabs">
          <button className={`tab ${tab === "ode" ? "active" : ""}`} onClick={() => setTab("ode")}>ODE Solver</button>
          <button className={`tab ${tab === "fourier" ? "active" : ""}`} onClick={() => setTab("fourier")}>Fourier Lab</button>
          <button className={`tab ${tab === "heat" ? "active" : ""}`} onClick={() => setTab("heat")}>1D Heat PDE</button>
        </div>
      </div>

      <div className="grid">
        <div className="card">
          {tab === "ode" && (
            <>
              <div className="field">
                <label>dy/dt = f(t, y) (comma-separated for systems)</label>
                <input value={rhsExpr} onChange={(e) => setRhsExpr(e.target.value)} />
              </div>
              <div className="field">
                <label>Initial state y0</label>
                <input value={y0} onChange={(e) => setY0(e.target.value)} />
              </div>
              <div className="field">
                <label>Final time t1</label>
                <input type="number" step="0.5" value={t1} onChange={(e) => setT1(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>Method</label>
                <select value={odeMethod} onChange={(e) => setOdeMethod(e.target.value)}>
                  <option value="euler">Euler</option>
                  <option value="heun">Heun</option>
                  <option value="rk4">Runge-Kutta 4 (RK4)</option>
                  <option value="rk45">Adaptive RK45</option>
                </select>
              </div>
            </>
          )}

          {tab === "fourier" && (
            <>
              <div className="field">
                <label>f(x) on [-pi, pi]</label>
                <input value={fourierExpr} onChange={(e) => setFourierExpr(e.target.value)} />
              </div>
              <div className="field">
                <label>Number of harmonics N: {nTerms}</label>
                <input type="range" min={1} max={50} value={nTerms} onChange={(e) => setNTerms(Number(e.target.value))} />
              </div>
            </>
          )}

          {tab === "heat" && (
            <>
              <div className="field">
                <label>Initial profile u(x, 0) on [0, 1]</label>
                <input value={heatExpr} onChange={(e) => setHeatExpr(e.target.value)} />
              </div>
              <div className="field">
                <label>Diffusivity alpha</label>
                <input type="number" step="0.01" value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>Scheme</label>
                <select value={heatMethod} onChange={(e) => setHeatMethod(e.target.value)}>
                  <option value="crank_nicolson">Crank-Nicolson (Implicit)</option>
                  <option value="ftcs">FTCS (Explicit)</option>
                </select>
              </div>
              {heatMatrix && (
                <div className="field">
                  <label>Time snapshot: t = {heatMatrix.t[timeIndex]?.toFixed(2)}</label>
                  <input
                    type="range"
                    min={0}
                    max={heatMatrix.t.length - 1}
                    value={timeIndex}
                    onChange={(e) => setTimeIndex(Number(e.target.value))}
                  />
                </div>
              )}
            </>
          )}

          <button className="btn" disabled={loading} onClick={() => void runLab(tab)}>
            {loading ? "Computing..." : "Run Simulation"}
          </button>
          {error && <div className="error">{error}</div>}
        </div>

        <div className="card">
          <div className="metrics">
            {Object.entries(metrics).map(([k, v]) => (
              <span key={k}>
                {k}: <strong>{v}</strong>
              </span>
            ))}
          </div>
          <LinePlot
            series={series}
            xLabel={tab === "ode" ? "t" : "x"}
            yLabel={tab === "heat" ? "u(x, t)" : "y"}
          />
        </div>
      </div>
    </div>
  );
}
