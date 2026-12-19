def rename_channels(raw):
    wrong_names = [
        "FP1",
        "FP2",
        "FPZ",
        "FZ",
        "CZ",
        "PZ",
        "IZ",
        "CPZ",
        "FCZ",
        "POZ",
        "OZ",
    ]

    rename_dict = {
        "FP1": "Fp1",
        "FP2": "Fp2",
        "FPZ": "Fpz",
        "FZ": "Fz",
        "CZ": "Cz",
        "PZ": "Pz",
        "IZ": "Iz",
        "CPZ": "CPz",
        "FCZ": "FCz",
        "POZ": "POz",
        "OZ": "Oz",
    }

    for ch in raw.info.ch_names:
        if ch in wrong_names:
            raw.rename_channels({ch: rename_dict[ch]})

    return raw
