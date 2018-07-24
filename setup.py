from distutils.core import setup

setup(
    name = 'mutsig-tools',
    version='0.1',
    description="Mutational signature tools.",
    author='Jonathan H. Huggins',
    author_email='jhuggins@mit.edu',
    url='https://bitbucket.org/jhhuggins/mutsig-tools/',
    packages=['mutsigtools'],
    package_data={'mutsigtools': ['data/*.tsv']},
    keywords = ['genomics', 'mutational signatures', 'cancer'],
    platforms='ALL',
)
