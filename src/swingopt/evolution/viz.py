from __future__ import annotations

import json
from pathlib import Path

from swingopt.evolution.genome import genome_summary


def build_viz_payload(report: dict, run_dir: Path) -> dict:
    lineage = report.get("lineage", [])
    generations = []
    for row in lineage:
        gen = row["generation"]
        m = row.get("best_metrics", {})
        top5 = []
        for t in row.get("top5", []):
            tm = t.get("metrics", {})
            top5.append({
                "id": t["id"],
                "fitness": t.get("fitness", 0),
                "pnl": tm.get("total_pnl", 0),
                "trades": tm.get("trades", 0),
                "win_rate": tm.get("win_rate", 0),
                "weighted_pnl": tm.get("weighted_pnl", 0),
            })
        windows = m.get("windows", {})
        generations.append({
            "generation": gen,
            "best_id": row.get("best_id"),
            "fitness": row.get("best_fitness", 0),
            "pnl": m.get("total_pnl", 0),
            "weighted_pnl": m.get("weighted_pnl", 0),
            "trades": m.get("trades", 0),
            "win_rate": m.get("win_rate", 0),
            "max_dd": m.get("max_dd", 0),
            "exposure_rate": m.get("exposure_rate", 0),
            "window_pnl": {k: windows[k].get("total_pnl", 0) for k in windows},
            "top5": top5,
        })

    global_best = report.get("validation_best", {})
    frozen = report.get("frozen_test", {})
    winner_genome = global_best.get("genome", {})
    return {
        "run_id": report.get("run_id"),
        "symbols": report.get("symbols"),
        "n_days": report.get("n_days"),
        "generations": report.get("generations"),
        "population_size": report.get("population_size"),
        "fitness_mode": report.get("fitness_mode"),
        "seed_genome": report.get("seed_genome"),
        "global_winner": {
            "id": global_best.get("genome_id"),
            "fitness": global_best.get("fitness"),
            "summary": genome_summary(winner_genome) if winner_genome else "",
        },
        "global_winner_metrics": {
            "fitness": global_best.get("fitness"),
            "frozen_pnl": frozen.get("total_pnl"),
            "frozen_trades": frozen.get("trades"),
            "frozen_wr": frozen.get("win_rate"),
            "frozen_expectancy": frozen.get("expectancy"),
        },
        "lineage": generations,
        "run_dir": str(run_dir),
        "winners_dir": str(run_dir / "winners"),
    }


def export_viz_payload(report: dict, run_dir: Path) -> Path:
    payload = build_viz_payload(report, run_dir)
    out = run_dir / "viz_payload.json"
    out.write_text(json.dumps(payload, indent=2, default=str))
    return out


def write_evolution_canvas(payload_path: Path, canvas_path: Path) -> None:
    payload = json.loads(payload_path.read_text())
    data_json = json.dumps(payload, indent=2)
    canvas_path.parent.mkdir(parents=True, exist_ok=True)
    canvas_path.write_text(
        f"""import {{
  BarChart,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  H2,
  H3,
  LineChart,
  Row,
  Stack,
  Stat,
  Table,
  Text,
  useHostTheme,
}} from "cursor/canvas";

const DATA = {data_json} as const;

export default function EvolutionRunCanvas() {{
  const theme = useHostTheme();
  const gens = DATA.lineage.map((g) => `Gen ${{g.generation}}`);
  const fitnessSeries = [{{
    name: "Best fitness",
    data: DATA.lineage.map((g) => g.fitness),
    tone: "info" as const,
  }}];
  const pnlSeries = [{{
    name: "Total PnL ($)",
    data: DATA.lineage.map((g) => g.pnl),
    tone: "success" as const,
  }}];
  const wrSeries = [{{
    name: "Win rate",
    data: DATA.lineage.map((g) => Math.round(g.win_rate * 1000) / 10),
    tone: "neutral" as const,
  }}];
  const tradeSeries = [{{
    name: "Trades",
    data: DATA.lineage.map((g) => g.trades),
    tone: "warning" as const,
  }}];

  const topRows = DATA.lineage.flatMap((g) =>
    g.top5.map((t, i) => ({{
      gen: g.generation,
      rank: i + 1,
      id: t.id,
      fitness: t.fitness.toFixed(2),
      pnl: `$${{Math.round(t.pnl).toLocaleString()}}`,
      trades: t.trades,
      wr: `${{(t.win_rate * 100).toFixed(1)}}%`,
    }})),
  );

  const w = DATA.global_winner_metrics;

  return (
    <Stack gap={20} style={{{{ padding: 24, color: theme.text.primary }}}}>
      <Stack gap={6}>
        <H1>Evolving Options Trader — {{DATA.run_id}}</H1>
        <Text style={{{{ color: theme.text.secondary }}}}>
          {{DATA.symbols?.join(", ")}} · {{DATA.n_days}}d backtest · pop {{DATA.population_size}} ·
          {{DATA.generations}} generations · {{DATA.fitness_mode}}
        </Text>
        <Text style={{{{ color: theme.text.secondary, fontSize: 12 }}}}>
          Source: {{DATA.run_dir}} · winners in {{DATA.winners_dir}}
        </Text>
      </Stack>

      <Grid columns={{2}} gap={16}>
        <Stat label="Global winner" value={{DATA.global_winner.id ?? "—"}} tone="info" />
        <Stat
          label="Winner fitness"
          value={{DATA.global_winner.fitness?.toFixed(2) ?? "—"}}
          tone="info"
        />
        <Stat
          label="Frozen test PnL"
          value={{w.frozen_pnl != null ? `$${{Math.round(w.frozen_pnl).toLocaleString()}}` : "—"}}
          tone={{w.frozen_pnl != null && w.frozen_pnl >= 0 ? "success" : "danger"}}
        />
        <Stat
          label="Frozen win rate"
          value={{w.frozen_wr != null ? `${{(w.frozen_wr * 100).toFixed(1)}}%` : "—"}}
          tone="neutral"
        />
      </Grid>

      <Card>
        <CardHeader title="Best fitness per generation" />
        <CardBody>
          <LineChart categories={{gens}} series={{fitnessSeries}} height={{220}} valueSuffix="" />
          <Text style={{{{ fontSize: 12, color: theme.text.secondary, marginTop: 8 }}}}>
            Y: fitness score · X: generation · best genome each gen
          </Text>
        </CardBody>
      </Card>

      <Grid columns={{2}} gap={16}>
        <Card>
          <CardHeader title="Total PnL (best per gen)" />
          <CardBody>
            <BarChart categories={{gens}} series={{pnlSeries}} height={{200}} valueSuffix="" />
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Trades & win rate" />
          <CardBody>
            <BarChart categories={{gens}} series={{[tradeSeries, wrSeries]}} height={{200}} valueSuffix="" />
            <Text style={{{{ fontSize: 12, color: theme.text.secondary, marginTop: 8 }}}}>
              Win rate series in percent
            </Text>
          </CardBody>
        </Card>
      </Grid>

      <Card>
        <CardHeader title="Top 5 per generation" />
        <CardBody>
          <Table
            columns={{[
              {{ key: "gen", header: "Gen", width: 48 }},
              {{ key: "rank", header: "#", width: 32 }},
              {{ key: "id", header: "Genome" }},
              {{ key: "fitness", header: "Fitness", align: "right" }},
              {{ key: "pnl", header: "PnL", align: "right" }},
              {{ key: "trades", header: "Trades", align: "right" }},
              {{ key: "wr", header: "WR", align: "right" }},
            ]}}
            rows={{topRows}}
          />
        </CardBody>
      </Card>

      <Card>
        <CardHeader title="Winner params" />
        <CardBody>
          <Text style={{{{ fontFamily: "monospace", fontSize: 13 }}}}>
            {{DATA.global_winner.summary}}
          </Text>
        </CardBody>
      </Card>
    </Stack>
  );
}}
"""
    )
