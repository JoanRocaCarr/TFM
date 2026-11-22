from epipred.download import download_world_bank

if __name__ == "__main__":
    for path in download_world_bank():
        print(path)
