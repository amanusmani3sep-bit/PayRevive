const pillars = [
  {
    title: "Failure Intelligence",
    description:
      "Diagnose soft and hard declines to separate recoverable revenue from permanent failures.",
  },
  {
    title: "Adaptive Decisioning",
    description:
      "Select optimal retry timing and recovery channels using Thompson Sampling bandits.",
  },
  {
    title: "Explainable Recovery",
    description:
      "Pair Scikit-learn and XGBoost predictions with SHAP explanations for every decision.",
  },
];

export default function HomePage() {
  const apiUrl =
    process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

  return (
    <main className="page">
      <header className="nav">
        <div className="brand">
          <span className="brandDot" aria-hidden="true" />
          <span>PayRevive</span>
        </div>
        <span className="statusPill">
          <span className="statusDot" aria-hidden="true" />
          Foundation v0.1
        </span>
      </header>

      <section className="hero">
        <span className="eyebrow">AI Payment Recovery Platform</span>
        <h1 className="title">
          Recover failed payments with clarity, not guesswork.
        </h1>
        <p className="subtitle">
          PayRevive is a modular platform designed to predict payment failure
          recoverability, optimize retry strategies, and integrate cleanly with
          modern checkout workflows.
        </p>
        <div className="actions">
          <a
            className="buttonPrimary"
            href={`${apiUrl}/docs`}
            target="_blank"
            rel="noreferrer"
          >
            API Documentation
          </a>
          <a
            className="buttonSecondary"
            href={`${apiUrl}/health`}
            target="_blank"
            rel="noreferrer"
          >
            Check /health
          </a>
        </div>
      </section>

      <section className="grid" aria-label="Planned capabilities">
        {pillars.map((pillar) => (
          <article className="card" key={pillar.title}>
            <h2 className="cardTitle">{pillar.title}</h2>
            <p className="cardText">{pillar.description}</p>
          </article>
        ))}
      </section>

      <footer className="footer">
        <span>PayRevive · Step 1 Monorepo Foundation</span>
        <span>FastAPI · Next.js · TypeScript</span>
      </footer>
    </main>
  );
}
