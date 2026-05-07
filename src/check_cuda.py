"""
Vérification de la disponibilité CUDA et des informations GPU.
Exécuter avec : python src/check_cuda.py
"""
import sys


def check_cuda():
    print("=" * 60)
    print("  VÉRIFICATION CUDA / GPU")
    print("=" * 60)

    # Vérification de la version Python
    print(f"\nPython version : {sys.version}")

    # Import PyTorch
    try:
        import torch
        print(f"PyTorch version : {torch.__version__}")
    except ImportError:
        print("ERREUR : PyTorch n'est pas installé.")
        print("  → Exécutez : pip install torch --index-url https://download.pytorch.org/whl/cu121")
        sys.exit(1)

    print()

    # Vérification CUDA
    if torch.cuda.is_available():
        print("✓ CUDA est disponible !")
        print(f"  → Version CUDA (PyTorch) : {torch.version.cuda}")
        print(f"  → Nombre de GPUs        : {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram_total = props.total_memory / (1024 ** 3)
            print(f"\n  GPU {i} : {props.name}")
            print(f"    VRAM totale    : {vram_total:.1f} Go")
            print(f"    Compute cap.   : {props.major}.{props.minor}")
            print(f"    SM count       : {props.multi_processor_count}")

        # Mémoire actuellement disponible
        free, total = torch.cuda.mem_get_info(0)
        print(f"\n  Mémoire libre  : {free / (1024**3):.2f} Go / {total / (1024**3):.2f} Go")

        # Test tensor GPU
        print("\n  Test calcul GPU...")
        x = torch.randn(1000, 1000, device="cuda")
        y = x @ x.T
        print(f"  ✓ Calcul GPU réussi (résultat shape : {y.shape})")

        # Recommandations de configuration
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print("\n" + "=" * 60)
        print("  RECOMMANDATIONS POUR config.py")
        print("=" * 60)
        if vram_gb >= 16:
            print(f"  VRAM détectée : {vram_gb:.1f} Go → Configuration haute performance")
            print("  BATCH_SIZE = 16, MAX_LENGTH = 256, GRADIENT_ACCUMULATION_STEPS = 1")
        elif vram_gb >= 8:
            print(f"  VRAM détectée : {vram_gb:.1f} Go → Configuration standard")
            print("  BATCH_SIZE = 8, MAX_LENGTH = 128, GRADIENT_ACCUMULATION_STEPS = 1")
        else:
            print(f"  VRAM détectée : {vram_gb:.1f} Go → Configuration économique")
            print("  BATCH_SIZE = 4, MAX_LENGTH = 128, GRADIENT_ACCUMULATION_STEPS = 2")

    else:
        print("✗ CUDA n'est PAS disponible.")
        print()
        print("  Raisons possibles :")
        print("  1. PyTorch CPU installé → réinstallez avec la commande CUDA :")
        print("     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        print("  2. Drivers NVIDIA manquants → installez les derniers pilotes NVIDIA")
        print("  3. Pas de GPU NVIDIA sur cette machine")
        print()
        print("  L'entraînement continuera sur CPU (très lent).")

    # Vérification Transformers
    print("\n" + "=" * 60)
    try:
        import transformers
        print(f"✓ Transformers version : {transformers.__version__}")
    except ImportError:
        print("✗ Transformers non installé → pip install transformers")

    try:
        import accelerate
        print(f"✓ Accelerate version   : {accelerate.__version__}")
    except ImportError:
        print("✗ Accelerate non installé → pip install accelerate")

    try:
        import sentencepiece
        print("✓ SentencePiece        : OK")
    except ImportError:
        print("✗ SentencePiece non installé → pip install sentencepiece")

    print("=" * 60)
    print("  Vérification terminée.")
    print("=" * 60)


if __name__ == "__main__":
    check_cuda()
