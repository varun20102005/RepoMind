from pathlib import Path
from git import Repo
import os
import re


BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BASE_DIR / "repositories"


SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".cpp", ".c", ".h",
    ".html", ".css", ".md", ".sql",
    ".json", ".yaml", ".yml",
    ".go", ".rs"
}


IGNORE_FOLDERS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    "vendor",
    ".next",
    "target"
}


IGNORE_FILES = {
    "package-lock.json",
    "credentials.json",
    "secrets.json",
    "composer.lock",
    "yarn.lock"
}


MAX_FILE_SIZE = 500_000


def clone_repository(repo_url):

    pattern = r"https://github\.com/([\w.-]+)/([\w.-]+)/?"

    match = re.fullmatch(pattern, repo_url.strip())

    if not match:
        raise ValueError("Invalid GitHub repository URL")

    owner, repo_name = match.groups()

    repo_name = repo_name.removesuffix(".git")

    if owner in {".", ".."} or repo_name in {"", ".", ".."}:
        raise ValueError("Invalid repository name")

    repo_path = REPO_DIR / owner / repo_name

    repo_path.parent.mkdir(parents=True, exist_ok=True)

    if repo_path.exists():
        print("Using existing local repository")
        Repo(repo_path)

    else:
        print("Cloning repository...")

        Repo.clone_from(
            f"https://github.com/{owner}/{repo_name}.git",
            repo_path,
            depth=1
        )

        print("Repository cloned successfully")

    return repo_path


def load_repository_files(repo_path):

    documents = []

    for root, directories, files in os.walk(repo_path):

        directories[:] = [
            directory
            for directory in directories
            if directory not in IGNORE_FOLDERS
            and not directory.startswith(".")
        ]

        for filename in files:

            file_path = Path(root) / filename

            if filename in IGNORE_FILES or filename.startswith("."):
                continue

            if file_path.is_symlink():
                continue

            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            try:

                if file_path.stat().st_size > MAX_FILE_SIZE:
                    continue

                content = file_path.read_text(encoding="utf-8")

                if not content.strip() or "\x00" in content:
                    continue

                document = {
                    "file_path": file_path.relative_to(
                        repo_path
                    ).as_posix(),
                    "content": content,
                    "extension": file_path.suffix.lower(),
                    "total_lines": len(content.splitlines()),
                    "total_characters": len(content)
                }

                documents.append(document)

            except (UnicodeError, OSError) as error:
                print(f"Skipping {filename}: {error}")

    return documents


def repository_statistics(documents):

    total_files = len(documents)

    total_lines = sum(
        document["total_lines"]
        for document in documents
    )

    total_characters = sum(
        document["total_characters"]
        for document in documents
    )

    file_types = {}

    for document in documents:

        extension = document["extension"]

        file_types[extension] = file_types.get(extension, 0) + 1

    print("\n----- Repository Statistics -----")
    print("Total files:", total_files)
    print("Total lines:", total_lines)
    print("Total characters:", total_characters)

    print("\nFile distribution:")

    for extension, count in sorted(file_types.items()):
        print(f"{extension}: {count}")


if __name__ == "__main__":

    url = input("Enter GitHub repository URL: ").strip()

    repository = clone_repository(url)

    documents = load_repository_files(repository)

    repository_statistics(documents)

    print("\n----- Sample Files -----")

    for document in documents[:10]:
        print(document["file_path"])