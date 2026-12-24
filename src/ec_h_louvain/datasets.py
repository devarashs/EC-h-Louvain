"""Download one of the datasets, check it, and print its licence and citations.

The datasets are not part of this repository, because they have their own terms.
Downloads are kept in .cache/datasets, which git ignores, and are checked against
a SHA-256 on each use. The golden tests use the same functions.
"""

import functools
import hashlib
import http.client
import shutil
import time
import urllib.request
from pathlib import Path

from ec_h_louvain import files

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "datasets"
ATTEMPTS = 3

# A fixed commit, so that the files cannot change under us.
BASE_URL = (
    "https://raw.githubusercontent.com/pawelwm/h-louvain/"
    "cd68d7915dfb295e8a8ac0ef7c2c09524c3c2d8c/datasets/"
)
SOCIOPATTERNS_LICENCE = (
    "CC BY-NC-SA 3.0 (non-commercial use only), "
    "http://creativecommons.org/licenses/by-nc-sa/3.0/"
)
CHODROW = (
    "P. S. Chodrow, N. Veldt and A. R. Benson, Generative hypergraph clustering: "
    "From blockmodels to modularity, Science Advances 7(28), 2021. "
    "https://doi.org/10.1126/sciadv.abh1303"
)
# Both files of a dataset, the hyperedges and the known communities ("labels"), have
# the same source, terms and citations. Labels are classrooms, or political parties.
DATASETS = {
    "contact-primary-school": {
        "sha256": "b3aa6d27740665bcbd2b7c26ce82878be26a46e58b130112c22e37657eb22bae",
        "labels_sha256": "0af10d34685f0c3caf56631ac290a838ef884317f56d7419208b7c22baedbefd",
        "source": "http://www.sociopatterns.org/datasets/primary-school-temporal-network-data/",
        "licence": SOCIOPATTERNS_LICENCE,
        "cite": [
            "J. Stehle et al., High-Resolution Measurements of Face-to-Face Contact "
            "Patterns in a Primary School, PLoS ONE 6(8), e23176, 2011. "
            "https://doi.org/10.1371/journal.pone.0023176",
            "V. Gemmetto, A. Barrat and C. Cattuto, Mitigation of infectious disease at "
            "school: targeted class closure vs school closure, BMC Infectious Diseases "
            "14:695, 2014. https://doi.org/10.1186/s12879-014-0695-9",
            CHODROW,
        ],
        "acknowledge": "the SocioPatterns collaboration, with a link to http://www.sociopatterns.org",
    },
    "contact-high-school": {
        "sha256": "487d6f265f69706fd926cfbcfaea9eebafab8abc35e4fac574a72544118563b6",
        "labels_sha256": "a429e9a9f7fd12f9d586dd06fd9803a821b7a09afdd55536543a5a3c3382741b",
        "source": "http://www.sociopatterns.org/datasets/high-school-contact-and-friendship-networks/",
        "licence": SOCIOPATTERNS_LICENCE,
        "cite": [
            "R. Mastrandrea, J. Fournet and A. Barrat, Contact Patterns in a High School: "
            "A Comparison between Data Collected Using Wearable Sensors, Contact Diaries "
            "and Friendship Surveys, PLoS ONE 10(9), e0136497, 2015. "
            "https://doi.org/10.1371/journal.pone.0136497",
            CHODROW,
        ],
    },
    "senate-bills": {
        "sha256": "cf45aa9f7dcf3c8bc4e41846f7ed805e8fc6eaa60d9e11dd6582f1dbef57c420",
        "labels_sha256": "f695607772852308418fb9cda7576987dc773c9431ec4c2de580229d158b47d8",
        "source": "https://www.cs.cornell.edu/~arb/data/senate-bills/",
        "licence": "none stated on the source page",
        "cite": [
            "J. H. Fowler, Connecting the Congress: A Study of Cosponsorship Networks, "
            "Political Analysis 14(4), 2006. https://doi.org/10.1093/pan/mpl002",
            "J. H. Fowler, Legislative cosponsorship networks in the US House and Senate, "
            "Social Networks 28(4), 2006. https://doi.org/10.1016/j.socnet.2005.11.003",
            CHODROW,
        ],
    },
}


class DatasetError(Exception):
    """A dataset could not be downloaded, or is not the expected file."""


def _download(url):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        # An interrupted download raises an HTTPException, which is not an OSError.
        except (OSError, http.client.HTTPException) as error:
            if attempt == ATTEMPTS:
                raise DatasetError(
                    f"Could not download {url} after {ATTEMPTS} attempts: {error}. "
                    "Check the network connection and try again."
                ) from error
            time.sleep(attempt)


def fetch(name, url, sha256, cache=CACHE):
    """Return the path of a verified local copy, downloading it if needed."""
    path = cache / f"{name}.txt"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    content = _download(url)
    actual = hashlib.sha256(content).hexdigest()
    if actual != sha256:
        raise DatasetError(f"{url} has SHA-256 {actual}, expected {sha256}.")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@functools.cache
def _fetch_once(name, kind):
    # functools.cache does not remember exceptions. Return them instead, so that
    # a missing connection is reported by every test without retrying each time.
    file = f"{kind}-{name}"
    sha256 = DATASETS[name]["sha256" if kind == "hyperedges" else "labels_sha256"]
    try:
        return fetch(file, f"{BASE_URL}{file}.txt", sha256)
    except DatasetError as error:
        return error


def dataset_path(name, kind="hyperedges"):
    """Return the path of a verified copy of one of DATASETS."""
    result = _fetch_once(name, kind)
    if isinstance(result, DatasetError):
        raise result
    return result


def labels(name):
    """Return the known community of every node. Line n of the file is for node n."""
    lines = dataset_path(name, "node-labels").read_text().split()
    return {str(node): int(label) for node, label in enumerate(lines, start=1)}


def identify(path):
    """Return the name of the dataset in a file, or None if it is not one of DATASETS."""
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return next((name for name in DATASETS if DATASETS[name]["sha256"] == sha256), None)


def install(source, output=files.DATASET):
    """Copy a dataset to where the pipeline reads it."""
    if output.is_file() and output.read_bytes() != source.read_bytes():
        raise DatasetError(
            f"{output} holds another dataset. Delete the whole folder {output.parent} "
            "first: it may also hold clusters of that dataset, which the steps would "
            "reuse for the new one."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, output)


def download(name):
    """Put a dataset in place and print its licence and citations."""
    labels(name)  # Only cached here. Scoring needs them later.
    install(dataset_path(name))
    entry = DATASETS[name]
    print(f"Saved {name} to {files.DATASET}")
    print(f"Source:  {entry['source']}")
    print(f"Licence: {entry['licence']}")
    print("Please cite:")
    for paper in entry["cite"]:
        print(f"- {paper}")
    if "acknowledge" in entry:
        print(f"Please acknowledge {entry['acknowledge']}")
