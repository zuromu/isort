"""Fast stream based import identification.
Eventually this will likely replace parse.py
"""

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import NamedTuple, TextIO

from ._parse_utils import (
    _ImportType,
    closes_parenthesized_import,
    collect_import_continuation,
    import_type,
    normalize_from_import_string,
    normalize_line,
    skip_line,
    split_semicolon_statements,
    strip_syntax,
)
from .comments import parse as parse_comments
from .settings import DEFAULT_CONFIG, Config

STATEMENT_DECLARATIONS: tuple[str, ...] = ("def ", "cdef ", "cpdef ", "class ", "@", "async def")


class Import(NamedTuple):
    line_number: int
    indented: bool
    module: str
    attribute: str | None = None
    alias: str | None = None
    cimport: bool = False
    file_path: Path | None = None

    def statement(self) -> str:
        import_cmd = "cimport" if self.cimport else "import"
        if self.attribute:
            import_string = f"from {self.module} {import_cmd} {self.attribute}"
        else:
            import_string = f"{import_cmd} {self.module}"
        if self.alias:
            import_string += f" as {self.alias}"
        return import_string

    def __str__(self) -> str:
        return (
            f"{self.file_path or ''}:{self.line_number} "
            f"{'indented ' if self.indented else ''}{self.statement()}"
        )


# Ignore DeepSource cyclomatic complexity check for this function.
# skipcq: PY-R1000
def imports(
    input_stream: TextIO,
    config: Config = DEFAULT_CONFIG,
    file_path: Path | None = None,
    top_only: bool = False,
) -> Iterator[Import]:
    """Parses a python file taking out and categorizing imports."""
    in_quote = ""

    indexed_input = enumerate(input_stream)
    # Statements that continue after a semicolon on a consumed continuation line,
    # kept with the index of the line they came from so line numbers stay correct.
    pending_lines: list[tuple[int, str, bool]] = []
    indented_override: bool | None = None
    while True:
        if pending_lines:
            index, raw_line, indented_override = pending_lines.pop(0)
        else:
            try:
                index, raw_line = next(indexed_input)
            except StopIteration:
                break
            indented_override = None
        statement_indented = (
            indented_override if indented_override is not None else raw_line.startswith((" ", "\t"))
        )
        (skipping_line, in_quote) = skip_line(raw_line, in_quote=in_quote)

        if top_only and not in_quote and raw_line.startswith(STATEMENT_DECLARATIONS):
            break
        if skipping_line:
            continue

        stripped_line = raw_line.strip().split("#")[0]
        if stripped_line.startswith(("raise", "yield")):
            if stripped_line == "yield":
                while not stripped_line or stripped_line == "yield":
                    try:
                        index, next_line = next(indexed_input)
                    except StopIteration:
                        break

                    stripped_line = next_line.strip().split("#")[0]
            while stripped_line.endswith("\\"):
                try:
                    index, next_line = next(indexed_input)
                except StopIteration:
                    break

                stripped_line = next_line.strip().split("#")[0]
            continue  # pragma: no cover

        statements = [
            statement.strip() for statement in split_semicolon_statements(raw_line.lstrip(), config)
        ]

        for statement in statements:
            line, _raw_line = normalize_line(statement)
            type_of_import = import_type(line, config)
            if type_of_import is None:
                continue  # pragma: no cover

            # PEP 810 lazy imports are identified by their ``lazy `` prefix.
            # Strip it so the remaining logic parses the underlying import
            # statement, matching the handling in ``parse.file_contents``.
            is_lazy = type_of_import in (_ImportType.LAZY_STRAIGHT, _ImportType.LAZY_FROM)
            if is_lazy:
                line = line[len("lazy ") :]
                type_of_import = (
                    _ImportType.STRAIGHT
                    if type_of_import is _ImportType.LAZY_STRAIGHT
                    else _ImportType.FROM
                )

            import_string, _ = parse_comments(line)

            identified_import = partial(
                Import,
                index + 1,  # line numbers use 1 based indexing
                statement_indented,
                file_path=file_path,
            )

            continuation_index = index

            def _get_next_line() -> tuple[str, str | None]:
                nonlocal continuation_index
                continuation_index, next_line = next(indexed_input)
                return parse_comments(next_line)

            line, import_string, extra_lines = collect_import_continuation(
                line,
                import_string,
                _get_next_line,
            )

            # A semicolon after the closing parenthesis ends the import; the rest of
            # the line is a separate statement and must not become import names.
            if extra_lines and ";" in line and closes_parenthesized_import(line):
                import_head, _, statement_tail = line.partition(";")
                import_string = import_string[: -len(line)] + import_head
                if statement_tail.strip():
                    pending_lines.append(
                        (continuation_index, statement_tail.strip(), statement_indented)
                    )

            if type_of_import is _ImportType.FROM:
                import_string = normalize_from_import_string(import_string)

            cimports: bool = " cimport " in import_string or import_string.startswith("cimport")

            identified_import = partial(identified_import, cimport=cimports)

            just_imports = [
                item.replace("{|", "{ ").replace("|}", " }")
                for item in strip_syntax(import_string).split()
            ]

            direct_imports = just_imports[1:]
            top_level_module = ""
            if "as" in just_imports and (just_imports.index("as") + 1) < len(just_imports):
                while "as" in just_imports:
                    attribute = None
                    as_index = just_imports.index("as")
                    if type_of_import is _ImportType.FROM:
                        attribute = just_imports[as_index - 1]
                        top_level_module = just_imports[0]
                        module = top_level_module + "." + attribute
                        alias = just_imports[as_index + 1]
                        direct_imports.remove(attribute)
                        direct_imports.remove(alias)
                        direct_imports.remove("as")
                        just_imports[1:] = direct_imports
                        if attribute == alias and config.remove_redundant_aliases:
                            yield identified_import(top_level_module, attribute)
                        else:
                            yield identified_import(top_level_module, attribute, alias=alias)

                    else:
                        module = just_imports[as_index - 1]
                        alias = just_imports[as_index + 1]
                        just_imports.remove(alias)
                        just_imports.remove("as")
                        just_imports.remove(module)
                        if module == alias and config.remove_redundant_aliases:
                            yield identified_import(module)
                        else:
                            yield identified_import(module, alias=alias)

            if just_imports:
                if type_of_import is _ImportType.FROM:
                    module = just_imports.pop(0)
                    for attribute in just_imports:
                        yield identified_import(module, attribute)
                else:
                    for module in just_imports:
                        yield identified_import(module)
