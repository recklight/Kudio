# -*- coding: utf-8 -*-
"""Data conversion/export helpers."""
from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, List, Optional, Union

from kudio import _textfile
from kudio._paths import given_path
from kudio.exceptions import DependencyError

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    'data2xlsx',
    'lowercase',
    'uppercase',
]

log = logging.getLogger(__name__)


def _pandas():
    try:
        import pandas as pd
        return pd
    except ImportError as e:
        raise DependencyError('pandas', extra='data') from e


def data2xlsx(data: Union[dict, pd.DataFrame], xlsx_dir: Union[str, Path],
              sheet_name: str, index: bool = False,
              fit_column: bool = True) -> Optional[str]:
    """Write a dict or DataFrame to a sheet of an ``.xlsx`` file.

    If the file already exists, the sheet is replaced; other sheets are kept.
    With ``fit_column=True``, column widths are auto-sized to the content.
    """
    xlsx_dir = given_path(xlsx_dir, 'xlsx_dir', 'data2xlsx')
    pd = _pandas()
    if isinstance(data, dict):
        try:
            data_frame = pd.DataFrame.from_dict(data, orient='columns')
        except Exception as e:
            log.error("data2xlsx: bad data: %s", e)
            return f'[data2xlsx] data error: {e}'
    elif isinstance(data, pd.DataFrame):
        data_frame = data
    else:
        return '[data2xlsx] check the data type'

    xlsx_dir = Path(xlsx_dir)
    # one writer for both cases, so a new file goes through fit_column too
    append = xlsx_dir.is_file()
    book = BytesIO(xlsx_dir.read_bytes() if append else b'')
    with pd.ExcelWriter(book, engine='openpyxl', mode='a' if append else 'w',
                        **({'if_sheet_exists': 'replace'} if append else {})) as writer:
        data_frame.to_excel(writer, sheet_name=sheet_name, index=index)
        if fit_column:
            from openpyxl.utils import get_column_letter
            worksheet = writer.book[sheet_name]
            for column_cells in worksheet.columns:
                length = max(len(str(cell.value)) for cell in column_cells)
                worksheet.column_dimensions[
                    get_column_letter(column_cells[0].column)].width = length
    _textfile.put(xlsx_dir, book.getvalue(), what='Excel file')
    return None


def lowercase(lst: Iterable) -> List[str]:
    """The strings in *lst*, lower-cased. Anything that is not a string is
    left out.

    :param lst: any iterable.
    :returns: a new list.

    >>> kudio.lowercase(['A.WAV', 3, 'Clean'])
    ['a.wav', 'clean']
    """
    return [_.lower() for _ in lst if isinstance(_, str)]


def uppercase(lst: Iterable) -> List[str]:
    """The strings in *lst*, upper-cased. Anything that is not a string is
    left out.

    :param lst: any iterable.
    :returns: a new list.

    >>> kudio.uppercase(['wav', None])
    ['WAV']
    """
    return [_.upper() for _ in lst if isinstance(_, str)]
