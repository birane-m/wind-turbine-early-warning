"""Tests de ce qui dépend du parc : fichiers choisis et numéros d'éolienne."""

import pytest

from download_data import select_files
from early_warning.farms import FARMS
from early_warning.loading import turbine_number


@pytest.mark.parametrize("member, number", [
    ("Turbine_Data_Kelmarsh_1_2016-01-03_-_2017-01-01_228.csv", 1),
    ("Status_Penmanshiel_01_2016-06-02_-_2017-01-01_1042.csv", 1),
    ("2023/Turbine_Data_Penmanshiel_15_2023-01-01_-_2024-01-01_1060.csv", 15),
])
def test_turbine_number(member, number):
    assert turbine_number(member) == number


def test_only_scada_archives_and_small_tables_are_downloaded():
    names = ["Penmanshiel_SCADA_2023_Q3 Q4_WT_01-10_5973.zip", "Penmanshiel_SCADA_2016_WT01-10_3107.zip",
             "Penmanshiel_PMU_4465.zip", "Penmanshiel_WT_static.csv"]
    assert select_files(names, None) == [names[1], names[0], names[3]]
    assert select_files(names, [2023]) == [names[0], names[3]]


def test_farms_do_not_share_their_folders():
    for attribute in ("raw", "processed", "results", "replacements"):
        assert len({getattr(farm, attribute) for farm in FARMS.values()}) == len(FARMS)
