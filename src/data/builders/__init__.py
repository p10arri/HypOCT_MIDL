from src.data.builders.base import DatasetBuilder
from src.data.builders.kermany import KermanyBuilder
from src.data.builders.nineclasses import NineClasses3DBuilder, NineClassesBuilder
from src.data.builders.octdl import OCTDLBuilder

# name -> (builder class, key used to look up the raw path in .private/dataset_path)
BUILDERS = {
    "nineclasses": (NineClassesBuilder, "nineclasses"),
    "nineclasses3d": (NineClasses3DBuilder, "nineclasses"),
    "kermany": (KermanyBuilder, "kermany"),
    "octdl": (OCTDLBuilder, "octdl"),
}

__all__ = [
    "BUILDERS",
    "DatasetBuilder",
    "KermanyBuilder",
    "NineClassesBuilder",
    "NineClasses3DBuilder",
    "OCTDLBuilder",
]
