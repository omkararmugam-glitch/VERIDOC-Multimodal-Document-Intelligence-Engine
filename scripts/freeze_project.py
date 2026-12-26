"""Record the project dependency closure, excluding unrelated inherited packages."""
import importlib.metadata as metadata
from pathlib import Path
import tomllib

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT=Path(__file__).resolve().parents[1]


def collect():
    project=tomllib.loads((ROOT/"pyproject.toml").read_text(encoding="utf-8"))["project"]
    roots=project["dependencies"]+sum([project["optional-dependencies"][name] for name in ("model","ocr","tracking","vision","test","audit")],[])
    roots+=["requests","matplotlib","setuptools","wheel","build"]
    pending=[Requirement(item) for item in roots]
    seen={}
    processed=set()
    environment=default_environment()
    while pending:
        requirement=pending.pop()
        name=canonicalize_name(requirement.name)
        extras=set(requirement.extras)|{""}
        if (name,frozenset(extras)) in processed:
            continue
        processed.add((name,frozenset(extras)))
        distribution=metadata.distribution(requirement.name)
        version=distribution.version
        if requirement.specifier and version not in requirement.specifier:
            raise ValueError(f"Incompatible project dependency: {name} {version} vs {requirement.specifier}")
        seen[name]=version
        for spec in distribution.requires or []:
            child=Requirement(spec)
            if child.marker is None or any(child.marker.evaluate({**environment,"extra":extra}) for extra in extras):
                pending.append(child)
    return seen


if __name__=="__main__":
    packages=collect()
    text="".join(f"{name}=={version}\n" for name,version in sorted(packages.items()))
    (ROOT/"requirements-lock.txt").write_text(text,encoding="utf-8")
    audit_dir=ROOT/"results/security"
    audit_dir.mkdir(parents=True,exist_ok=True)
    advisory="".join(f"{name}=={version.removesuffix('+cpu') if name in {'torch','torchvision'} else version}\n"
                     for name,version in sorted(packages.items()))
    (audit_dir/"advisory-input-final.txt").write_text(advisory,encoding="utf-8")
    print(f"Project dependency closure: {len(packages)} pinned distributions.")
