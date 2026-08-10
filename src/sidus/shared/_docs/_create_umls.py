"""code to create and parse uml documents."""

import pathlib
import subprocess
import warnings


def create_base_umls(
    pkg_directory: pathlib.Path | None = None, pkg_name: str = "sidus"
) -> pathlib.Path:
    """Run pyreverse on the directory to create the base uml diagrams.

    use main package directory.
    """
    if pkg_directory is None:
        pkg_directory = pathlib.Path.resolve(pathlib.Path("../../../.."))
    output_directory = pathlib.Path(pkg_directory, "docs/intro/umls")
    cmd = ["pyreverse", pkg_name, "-o", "puml", "-d", output_directory, "-A"]
    proc = subprocess.run(  # noqa: S603
        cmd, check=False, capture_output=True, cwd=pkg_directory
    )
    if proc.returncode != 0:
        msg = (
            f"Command '{' '.join(cmd)}' failed with return code "
            f"{proc.returncode}.\n Standard output:\n{proc.stdout.decode()}\n"
            f"Standard error:\n{proc.stderr.decode()}"
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return output_directory


def parse_class_umls_by_pkg(
    output_directory: pathlib.Path, pkg_name: str = "sidus"
) -> tuple[dict[str, list[str]], list[str]]:
    """Separate the classes uml from pyreverse by head pkg name."""
    classes = {}
    associations = []
    in_class = False
    package_name = None
    #
    with pathlib.Path(output_directory, "classes.puml").open(
        "r", encoding="utf-8"
    ) as class_puml:
        for line in class_puml:
            if in_class:
                classes[package_name].append(line)
                if "}" in line:
                    in_class = False
            elif "class " in line:
                in_class = True
                package_name = line.split(f"{pkg_name}.")[1].split(".")[0]
                if package_name in classes:
                    classes[package_name].append(line)
                else:
                    classes[package_name] = [line]
            elif pkg_name in line:
                associations.append(line)
    return classes, associations


def create_uml_links(class_def_line: str) -> str:
    """Create uml links on classes."""
    if "class" not in class_def_line:
        return class_def_line
    full_name = class_def_line.split("as ")[1].replace(" {\n", "")
    class_link = full_name.replace(".", "/").replace("src", "../_generated")
    class_link = f" [[{class_link}.html]] {{"
    return class_def_line.replace(" {", class_link)


def create_class_umls(output_directory: pathlib.Path, classes: dict[str, list[str]]) -> None:
    """Create individual uml files by head pkg names (no associations)."""
    for class_name, class_def in classes.items():
        with pathlib.Path(output_directory, class_name).open(
            "w", encoding="utf-8"
        ) as class_puml:
            class_puml.write(f"@startuml {class_name}\n")
            class_puml.write("set namespaceSeparator none\n")
            class_puml.write(f"package {class_name} {{\n")
            class_def_lines = [
                f"  {create_uml_links(class_def_line)}" for class_def_line in class_def
            ]
            class_puml.writelines(class_def_lines)
            class_puml.write("}\n")
            class_puml.write("@enduml")


def create_associations_uml(output_directory: pathlib.Path, associations: list[str]) -> None:
    """Create a uml file for class associations."""
    with pathlib.Path(output_directory, "associations_").open(
        "w", encoding="utf-8"
    ) as associations_puml:
        associations_puml.write("@startuml associations\n")
        associations_lines = [f"{association_line}" for association_line in associations]
        associations_puml.writelines(associations_lines)
        associations_puml.write("@enduml")


def create_pkg_sep_classes_uml(
    output_directory: pathlib.Path,
    classes: dict[str, list[str]],
    associations_lines: list[str] | None = None,
    *,
    no_guts: bool | None = None,
) -> None:
    """Create a class uml file with classes sep by head pkg names w assos."""
    n = "classes_no_guts_" if no_guts else "classes_"
    with pathlib.Path(output_directory, n).open("w", encoding="utf-8") as classes_puml:
        classes_puml.write(f"@startuml {n}\n")
        classes_puml.write("set namespaceSeparator none\n")
        #
        for class_name, class_def in classes.items():
            classes_puml.write(f"package {class_name} {{\n")
            for class_def_line in class_def:
                if no_guts:
                    if "class" in class_def_line:
                        classes_puml.write(f"  {create_uml_links(class_def_line)}")
                        classes_puml.write("  }\n")
                else:
                    classes_puml.write(f"  {create_uml_links(class_def_line)}")
            classes_puml.write("}\n")
        #
        if associations_lines is not None:
            classes_puml.writelines(associations_lines)
        classes_puml.write("@enduml")
