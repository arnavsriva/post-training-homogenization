"""Results in three copies (D-076): the Modal output Volume (the complete set), Google Drive
(the working copy) and the author's laptop. Copies are made unit by unit, shard files before
the manifest that lists them, each file checked against the sha256 its manifest records.
Nothing here imports the Modal SDK: the Volume is reached through the `modal` CLI.
"""
