"""Compatibility commands for existing source checkouts."""

from setuptools import Command, setup


class GetVersionCommand(Command):
    description = "show the package version"
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        print(self.distribution.get_version())


class DownloadDatasets(Command):
    """A custom command to download the datasets used in the examples."""

    description = "downloads the datasets used in the examples"
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        from test.resources.data import DATASETS

        for dataset in DATASETS:
            dataset.download()


setup(
    cmdclass={
        "get_project_version": GetVersionCommand,
        "download_datasets": DownloadDatasets,
    }
)
