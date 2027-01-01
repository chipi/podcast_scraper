"""The verticals this tree ships, each a module in a package of its own.

A module is everything of one vertical: the data that goes into the database (its ontology module,
its mappings, its sources, its own lists) and the code that cannot be data (its readers, its
content types). It registers through the extension interface, as an installed package would, and
the platform runs with none of them.
"""
