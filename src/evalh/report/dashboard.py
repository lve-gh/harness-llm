import json
import os
from pathlib import Path
from typing import TypedDict, cast

import altair as alt
import streamlit as st

from evalh.runner.run import Result, Summary


class ScoreRow(TypedDict):
    model: str
    prompt: str
    n: int
    seed: int
    value: float
    low: float
    high: float
    run: str
    label: str


def load_runs(directory: Path) -> list[Summary]:
    runs = []
    for path in sorted(directory.glob("*/summary.json")):
        try:
            run = cast(Summary, json.loads(path.read_text(encoding="utf-8")))
            if run["run_id"] == path.parent.name and (path.parent / "predictions.jsonl").is_file():
                runs.append(run)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return runs


def main() -> None:
    st.set_page_config(page_title="Harness LLM", layout="wide")
    st.title("Оценка языковых моделей")
    directory = Path(os.environ.get("EVALH_RUNS_DIR", ".evalh/runs"))
    runs = load_runs(directory)
    if not runs:
        st.info("Запустите evalh run или укажите каталог результатов через EVALH_RUNS_DIR.")
        return
    tasks = sorted({run["task"] for run in runs})
    models = sorted({run["model"] for run in runs})
    selected_task = st.selectbox("Задача", tasks)
    selected_models = st.multiselect("Модели", models, default=models)
    filtered = [
        run for run in runs if run["task"] == selected_task and run["model"] in selected_models
    ]
    metrics = sorted({metric for run in filtered for metric in run["metrics"]})
    if not metrics:
        st.info("Выберите хотя бы одну модель с результатами по этой задаче.")
        return
    metric = st.selectbox("Метрика", metrics)
    if metric is None:
        return
    scores: list[ScoreRow] = []
    for run in filtered:
        if metric not in run["metrics"]:
            continue
        result = run["metrics"][metric]
        scores.append(
            {
                "model": run["model"],
                "prompt": run["prompt"],
                "n": run["count"],
                "seed": run["seed"],
                "value": result["value"],
                "low": result["low"],
                "high": result["high"],
                "run": run["run_id"],
                "label": f"{run['model']} · {run['prompt']} · {run['run_id'][:6]}",
            }
        )
    scores.sort(key=lambda row: row["value"], reverse=True)
    st.subheader("Лидерборд")
    chart = alt.Chart(alt.Data(values=scores)).encode(  # type: ignore[no-untyped-call]
        y=alt.Y("label:N", title=None, sort=[str(row["label"]) for row in scores]),
        color=alt.Color("prompt:N", title="Промпт"),
        tooltip=["model:N", "prompt:N", "n:Q", "seed:Q", "value:Q", "low:Q", "high:Q"],
    )
    scale = alt.Scale(domain=[0, 1])
    x = alt.X(
        "value:Q",
        title="Метрика и 95% bootstrap-интервал",
        scale=scale,
        axis=alt.Axis(format="%"),
    )
    interval = chart.mark_rule().encode(x=alt.X("low:Q", scale=scale), x2="high:Q")
    st.altair_chart(interval + chart.mark_point(filled=True).encode(x=x), width="stretch")
    st.dataframe(
        [{k: v for k, v in row.items() if k != "label"} for row in scores], hide_index=True
    )

    st.subheader("Ошибки")
    labels = {str(row["run"]): str(row["label"]) for row in scores}
    run_id = st.selectbox("Прогон", list(labels), format_func=labels.__getitem__)
    if run_id is None:
        return
    with (directory / run_id / "predictions.jsonl").open(encoding="utf-8") as stream:
        predictions = [cast(Result, json.loads(line)) for line in stream]
    errors = [prediction for prediction in predictions if not prediction["correct"]]
    st.caption(f"Ошибок {len(errors)} из {len(predictions)}")
    if errors:
        st.dataframe(errors, hide_index=True)
        by_id = {row["id"]: row for row in errors}
        example = st.selectbox("ID примера", list(by_id))
        if example is not None:
            row = by_id[example]
            st.text(row["prompt"])
            st.text(f"Эталон: {row['expected']}\nОтвет модели: {row['response']}")


if __name__ == "__main__":
    main()
