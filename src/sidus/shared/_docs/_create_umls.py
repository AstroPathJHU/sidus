"""code to create and parse uml documents"""

import pathlib
import subprocess
import os


def create_base_umls(pkg_directory=None, pkg_name="sidus"):
    """run pyreverse on the directory to create the base uml diagrams.
    use main package directory.
    """
    if pkg_directory is None:
        pkg_directory = os.path.abspath("../../../..")
    output_directory = pathlib.Path(pkg_directory, "docs/intro/umls")
    cmd = ["pyreverse", pkg_name, "-o", "puml", "-d", output_directory, "-A"]
    subprocess.run(cmd, check=True, cwd=pkg_directory)
    proc = subprocess.run(cmd, check=True, cwd=pkg_directory)
    if proc.returncode != 0:
        print(proc)
    return output_directory


def parse_class_umls_by_pkg(output_directory, pkg_name="sidus"):
    """separate the classes uml from pyreverse by head pkg name"""
    classes = {}
    associations = []
    in_class = False
    package_name = None
    #
    with open(
        pathlib.Path(output_directory, "classes.puml"), "r", encoding="utf-8"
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


def create_uml_links(class_def_line):
    """create uml links on classes"""
    if "class" not in class_def_line:
        return class_def_line
    full_name = class_def_line.split("as ")[1].replace(" {\n", "")
    class_link = full_name.replace(".", "/").replace("src", "../_generated")
    class_link = f" [[{class_link}.html]] {{"
    return class_def_line.replace(" {", class_link)


def create_class_umls(output_directory, classes):
    """create individual uml files by head pkg names (no associations)"""
    for class_name, class_def in classes.items():
        with open(
            pathlib.Path(output_directory, class_name), "w", encoding="utf-8"
        ) as class_puml:
            class_puml.write(f"@startuml {class_name}\n")
            class_puml.write("set namespaceSeparator none\n")
            class_puml.write(f"package {class_name} {{\n")
            for class_def_line in class_def:
                class_puml.write(f"  {create_uml_links(class_def_line)}")
            class_puml.write("}\n")
            class_puml.write("@enduml")


def create_associations_uml(output_directory, associations):
    """create a uml file for class associations"""
    with open(
        pathlib.Path(output_directory, "associations_"), "w", encoding="utf-8"
    ) as associations_puml:
        associations_puml.write("@startuml associations\n")
        for associations_line in associations:
            associations_puml.write(f"{associations_line}")
        associations_puml.write("@enduml")


def create_pkg_sep_classes_uml(
    output_directory, classes, associations=None, no_guts=False
):
    """create a class uml file with classes sep by head pkg names w assos"""
    if no_guts:
        n = "classes_no_guts_"
    else:
        n = "classes_"
    with open(
        pathlib.Path(output_directory, n), "w", encoding="utf-8"
    ) as classes_puml:
        classes_puml.write(f"@startuml {n}\n")
        classes_puml.write("set namespaceSeparator none\n")
        #
        for class_name, class_def in classes.items():
            classes_puml.write(f"package {class_name} {{\n")
            for class_def_line in class_def:
                if no_guts:
                    if "class" in class_def_line:
                        classes_puml.write(
                            f"  {create_uml_links(class_def_line)}"
                        )
                        classes_puml.write("  }\n")
                else:
                    classes_puml.write(f"  {create_uml_links(class_def_line)}")
            classes_puml.write("}\n")
        #
        if associations is not None:
            for associations_line in associations:
                classes_puml.write(f"{associations_line}")
        classes_puml.write("@enduml")
