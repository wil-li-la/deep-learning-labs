"""五個 lab 各自有一個叫 `model` 的套件，而且有些函式只存在 notebook 或會直接開始訓練的腳本裡。
這裡提供兩種載入方式，讓測試跑到的就是 repo 裡那份程式，不用另外複製一份。"""
import ast
import importlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_package(lab, alias):
    """把 <lab>/model 載入成名稱不會互撞的套件，例如 lab01_model。"""
    if alias in sys.modules:
        return sys.modules[alias]
    folder = ROOT / lab / "model"
    spec = importlib.util.spec_from_file_location(
        alias, folder / "__init__.py", submodule_search_locations=[str(folder)])
    if not (folder / "__init__.py").exists():  # 沒有 __init__.py 的 namespace package
        spec = importlib.machinery.ModuleSpec(alias, None, is_package=True)
        spec.submodule_search_locations = [str(folder)]
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    if spec.loader is not None:
        spec.loader.exec_module(module)
    return module


def read_code(path):
    """.py 直接讀；.ipynb 把所有 code cell 接起來。"""
    if path.suffix != ".ipynb":
        return path.read_text(encoding="utf-8")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def load_names(path, names, namespace):
    """只執行檔案最外層指定名稱的函式和常數，其他（載入資料、訓練）都不執行。"""
    wanted, picked = set(names), []
    for node in ast.parse(read_code(path)).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined = {node.name}
        elif isinstance(node, ast.Assign):
            defined = {t.id for t in node.targets if isinstance(t, ast.Name)}
        else:
            continue
        if defined & wanted:
            picked.append(node)
            wanted -= defined
    if wanted:
        raise LookupError(f"{path.name} 裡找不到 {sorted(wanted)}")
    exec(compile(ast.Module(picked, []), str(path), "exec"), namespace)
    return namespace
