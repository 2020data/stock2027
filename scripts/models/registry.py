from typing import Callable, Dict
import pandas as pd

MODEL_REGISTRY: Dict[str, Callable[[pd.DataFrame, dict], dict]] = {}


def register_model(name: str):
    """裝飾器：將數學分析模組登錄至全域註冊表。"""
    def decorator(func: Callable[[pd.DataFrame, dict], dict]):
        MODEL_REGISTRY[name] = func
        return func
    return decorator


def run_model(name: str, df: pd.DataFrame, params: dict | None = None) -> dict:
    if name not in MODEL_REGISTRY:
        return {
            "module": name,
            "title": name,
            "badge": {"text": "未登錄模組", "tone": "neutral"},
            "metrics": {},
            "error": f"找不到模型：{name}",
        }
    return MODEL_REGISTRY[name](df, params or {})
