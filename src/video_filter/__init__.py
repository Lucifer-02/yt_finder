"""Select transcripts from the collector's database; the only reader of its schema.

It plays the role of the SQL query in front of search: its output follows the input
contract of :mod:`video_search.documents`, which search consumes without knowing how
or where transcripts are stored.
"""

import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())
