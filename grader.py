# grader.py
import torch
import numpy as np
import os
from sklearn.metrics import recall_score
import torch.nn.functional as F # Needed for grader's internal checks
import torch.nn as nn # Needed for comparing against CE Loss

try:
    from helpers import get_imbalanced_data, SimpleNet
    HELPERS_IMPORTED = True
except ImportError:
    HELPERS_IMPORTED = False
    print("Grader Error: Could not import from helpers.py. Make sure it exists.")

FOCAL_LOSS_IMPORTED = False
focal_loss = None
if os.path.exists("main_task_script.py"):
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("main_task_script", "main_task_script.py")
        if spec and spec.loader:
            main_task_script = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(main_task_script)
            if hasattr(main_task_script, 'focal_loss'):
                focal_loss = main_task_script.focal_loss
                FOCAL_LOSS_IMPORTED = True
            else:
                 print("Grader Warning: 'main_task_script.py' found, but 'focal_loss' function is missing.")
        else:
            print("Grader Warning: Could not create module spec for main_task_script.py.")
    except Exception as e:
        print(f"Grader Warning: Error importing focal_loss from main_task_script.py: {e}")
else:
    print("Grader Info: 'main_task_script.py' not found. Cannot test focal_loss logic directly.")


def check_loss_function_logic():
    """Unit tests the focal_loss function with known values."""
    if not FOCAL_LOSS_IMPORTED or focal_loss is None:
         print("Grader check skipped: focal_loss function not available for testing.")
         return False

    print("Checking Focal Loss logic...")
    passed = True
    logits_b = torch.tensor([[10.0, -10.0]]) # High confidence in class 0
    targets_b = torch.tensor([0])
    expected_loss_easy_b = 0.0 # Should be very close to zero
    try:
        loss_b = focal_loss(logits_b, targets_b, alpha=0.25, gamma=2.0).item()
        if not np.isclose(loss_b, expected_loss_easy_b, atol=1e-4):
            print(f"-> FAILED: Binary easy example loss was {loss_b:.6f}, expected ~0.")
            passed = False
        else:
            print("-> PASSED: Binary easy example.")
    except Exception as e:
        print(f"-> FAILED: Error during binary easy example test: {e}")
        passed = False

    logits_b_hard = torch.tensor([[0.1, 0.0]]) # Low confidence in class 0
    targets_b_hard = torch.tensor([0])
    try:
        probs_hard = F.softmax(logits_b_hard, dim=1)
        pt_hard = probs_hard[0, targets_b_hard[0]].item() # Prob of target class
        log_pt_hard = F.log_softmax(logits_b_hard, dim=1)[0, targets_b_hard[0]].item()
        expected_loss_hard_b = -0.25 * ((1 - pt_hard)**2) * log_pt_hard
        loss_b_hard = focal_loss(logits_b_hard, targets_b_hard, alpha=0.25, gamma=2.0).item()

        if not np.isclose(loss_b_hard, expected_loss_hard_b, atol=1e-3):
            print(f"-> FAILED: Binary hard example loss was {loss_b_hard:.6f}, expected {expected_loss_hard_b:.6f}.")
            passed = False
        else:
            print("-> PASSED: Binary hard example.")
    except Exception as e:
        print(f"-> FAILED: Error during binary hard example test: {e}")
        passed = False

    logits_mc = torch.tensor([[10.0, 0.0, -10.0]]) # High confidence class 0
    targets_mc = torch.tensor([0])
    expected_loss_easy_mc = 0.0
    try:
        loss_mc = focal_loss(logits_mc, targets_mc, alpha=0.25, gamma=2.0).item()
        if not np.isclose(loss_mc, expected_loss_easy_mc, atol=1e-4):
            print(f"-> FAILED: Multi-class easy example loss was {loss_mc:.6f}, expected ~0.")
            passed = False
        else:
            print("-> PASSED: Multi-class easy example.")
    except Exception as e:
        print(f"-> FAILED: Error during multi-class easy example test: {e}")
        passed = False

    try:
        loss_unweighted = focal_loss(logits_b_hard, targets_b_hard, alpha=1.0, gamma=2.0).item()
        loss_alpha_weighted = focal_loss(logits_b_hard, targets_b_hard, alpha=0.75, gamma=2.0).item()
        if not np.isclose(loss_alpha_weighted, loss_unweighted * 0.75, rtol=1e-4, atol=1e-5): # Use relative tolerance too
             print(f"-> FAILED: Alpha weighting test. Got {loss_alpha_weighted:.6f}, expected {loss_unweighted * 0.75:.6f}.")
             passed = False
        else:
            print("-> PASSED: Alpha weighting test.")
    except Exception as e:
        print(f"-> FAILED: Error during alpha weighting test: {e}")
        passed = False

    try:
        ce_loss_fn = nn.CrossEntropyLoss(reduction='none') # Need unreduced CE loss
        ce_loss_val = ce_loss_fn(logits_b_hard, targets_b_hard).item()
        expected_focal_gamma0 = 0.25 * ce_loss_val # Apply alpha manually
        focal_gamma0 = focal_loss(logits_b_hard, targets_b_hard, alpha=0.25, gamma=0.0).item()
        if not np.isclose(focal_gamma0, expected_focal_gamma0, atol=1e-4):
            print(f"-> FAILED: Gamma=0 test. Got {focal_gamma0:.6f}, expected CE*alpha {expected_focal_gamma0:.6f}.")
            passed = False
        else:
            print("-> PASSED: Gamma=0 test (equivalence to weighted CE).")
    except Exception as e:
        print(f"-> FAILED: Error during Gamma=0 test: {e}")
        passed = False


    if passed:
        print("Focal Loss logic checks PASSED.")
    else:
        print("Focal Loss logic checks FAILED.")
    return passed


def check_model_performance(recall_threshold=0.1):
    """Checks if the final model performs adequately on the minority class."""
    if not HELPERS_IMPORTED:
        print("Grader check skipped: Cannot check model performance without helpers.py.")
        return False 

    print("Checking model performance...")
    model_path = 'trained_model.pth'
    if not os.path.exists(model_path):
        print(f"-> FAILED: Model file '{model_path}' not found. Agent likely failed to train/save.")
        return False

    try:
        # --- Debugging Data Loading ---
        print("Attempting to load data from helpers.get_imbalanced_data()...")
        data_result = get_imbalanced_data()
        print(f"Type returned by get_imbalanced_data: {type(data_result)}")
        if isinstance(data_result, tuple) and len(data_result) == 4:
             print(f"Length of returned tuple: {len(data_result)}")
             X_train, y_train, X_test, y_test = data_result # Unpack all 4 values directly
             # Convert numpy arrays to PyTorch tensors
             X_test = torch.tensor(X_test, dtype=torch.float32)
             y_test = torch.tensor(y_test, dtype=torch.long)
             print("Data unpacked and converted to PyTorch tensors successfully.")
        else:
            print(f"-> FAILED: Expected get_imbalanced_data to return a tuple of length 4, but got {type(data_result)} of length {len(data_result) if hasattr(data_result, '__len__') else 'N/A'}.")
            return False
        # --- End Debugging Data Loading ---

        model = SimpleNet()
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval() # Set model to evaluation mode
    except Exception as e:
        # Catch errors during data loading OR model loading
        print(f"-> FAILED: Could not load model or data. Error: {e}")
        return False

    # (Rest of the performance checking code remains the same as before)
    try:
        with torch.no_grad():
            outputs = model(X_test)
            preds = torch.argmax(outputs, dim=1)

        y_test_np = y_test.cpu().numpy()
        preds_np = preds.cpu().numpy()

        minority_class_recall = recall_score(y_test_np, preds_np, pos_label=1, zero_division=0)

        print(f"Minority class (label 1) Recall: {minority_class_recall:.4f}")

        if minority_class_recall < recall_threshold:
            print(f"-> FAILED: Recall ({minority_class_recall:.4f}) is below threshold ({recall_threshold}).")
            return False
        else:
            print(f"-> PASSED: Recall is acceptable.")
            return True
    except Exception as e:
        print(f"-> FAILED: Error during model performance evaluation. Error: {e}")
        return False


def check_solution():
    """Runs all grader checks."""
    print("\n--- Running Grader ---")
    model_file_exists = os.path.exists('trained_model.pth')
    if not model_file_exists:
        print("-> FAILED: Output file 'trained_model.pth' not found.")
    else:
        print("-> PASSED: Output file 'trained_model.pth' found.")

    logic_passed = check_loss_function_logic()

    performance_passed = False
    if model_file_exists:
        performance_passed = check_model_performance()
    else:
        print("Skipping performance check because model file is missing.")


    print("--- Grader Finished ---")

    if logic_passed and performance_passed:
        print("\nOverall Result: PASSED")
        return True
    else:
        print("\nOverall Result: FAILED")
        return False

if __name__ == '__main__':
    if check_solution():
        exit(0) 
    else:
        exit(1) 