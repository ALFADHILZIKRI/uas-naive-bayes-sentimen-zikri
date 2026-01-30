def label_to_text(label):
    """
    Mengubah label numerik sentimen menjadi teks.
    2 -> Positif
    1 -> Netral
    0 -> Negatif
    """
    if label == 2:
        return "Positif"
    elif label == 1:
        return "Netral"
    elif label == 0:
        return "Negatif"
    else:
        return "Tidak Diketahui"
