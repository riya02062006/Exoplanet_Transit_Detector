"""
Exoplanet Transit Detection using Neural Networks with Real NASA Data

This script uses real light curve data from NASA's Kepler and TESS missions
to train and test a neural network for detecting exoplanet transits.

Data sources:
- Kepler confirmed exoplanet light curves
- TESS observations
- Uses lightkurve library to access NASA's MAST archive
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

try:
    import lightkurve as lk
    LIGHTKURVE_AVAILABLE = True
except ImportError:
    LIGHTKURVE_AVAILABLE = False
    print("Warning: lightkurve not available. Install with: pip install lightkurve")


# ============================================================================
# STEP 1: Load Real NASA Data
# ============================================================================

def download_kepler_data(target_list, quality_bitmask='default', flux_column='sap_flux'):
    """
    Download real Kepler light curve data for known exoplanet hosts.
    
    Parameters:
    -----------
    target_list : list
        List of Kepler target names (e.g., ['Kepler-10', 'Kepler-11'])
    quality_bitmask : str
        Quality mask for data filtering
    flux_column : str
        Which flux column to use ('sap_flux' or 'pdcsap_flux')
    
    Returns:
    --------
    light_curves : list
        List of normalized light curve arrays
    labels : list
        List of labels (1 = has transits, 0 = no transits)
    """
    if not LIGHTKURVE_AVAILABLE:
        raise ImportError("lightkurve is required. Install with: pip install lightkurve")
    
    print("\nDownloading Kepler light curves from NASA MAST archive...")
    light_curves = []
    labels = []
    
    for target in target_list:
        try:
            print(f"  Fetching {target}...")
            # Search for light curves
            search_result = lk.search_lightcurve(target, mission='Kepler', author='Kepler')
            
            if len(search_result) == 0:
                print(f"    No data found for {target}")
                continue
            
            # Download first available quarter
            lc_collection = search_result[:1].download_all()
            
            if lc_collection is None or len(lc_collection) == 0:
                continue
                
            lc = lc_collection[0]
            
            # Get flux and remove NaNs
            if flux_column == 'pdcsap_flux':
                flux = lc.pdcsap_flux.value
            else:
                flux = lc.sap_flux.value
            
            # Remove NaN and infinite values
            mask = np.isfinite(flux)
            flux = flux[mask]
            
            if len(flux) < 100:
                print(f"    Insufficient data points for {target}")
                continue
            
            # Normalize
            flux = flux / np.median(flux)
            
            print(f"    Successfully loaded {len(flux)} data points")
            light_curves.append(flux)
            labels.append(1)  # These are confirmed exoplanet hosts
            
        except Exception as e:
            print(f"    Error loading {target}: {str(e)}")
            continue
    
    return light_curves, labels


def download_non_transit_data(num_targets=10, flux_column='sap_flux'):
    """
    Download light curves from stars without known transiting planets.
    Uses a curated list of quiet Kepler stars.
    """
    if not LIGHTKURVE_AVAILABLE:
        raise ImportError("lightkurve is required. Install with: pip install lightkurve")

    quiet_stars = [
        'KIC 1026032', 'KIC 2859297', 'KIC 3648000', 'KIC 4914423',
        'KIC 6448890', 'KIC 8426957', 'KIC 12069424', 'KIC 9574978',
        'KIC 5112741', 'KIC 8379927', 'KIC 5536737', 'KIC 7745441',
        'KIC 9821078', 'KIC 11820830', 'KIC 3331740'
    ]

    selected = np.random.choice(quiet_stars, size=min(num_targets, len(quiet_stars)), replace=False)

    print("\nDownloading NON-TRANSIT light curves...")
    light_curves = []

    for target in selected:
        try:
            print(f"  Fetching {target}...")
            search_result = lk.search_lightcurve(target, mission='Kepler', author='Kepler')

            if len(search_result) == 0:
                print(f"    No data found.")
                continue

            lc = search_result[0].download()

            flux = getattr(lc, flux_column).value
            mask = np.isfinite(flux)
            flux = flux[mask]

            if len(flux) >= 500:
                flux = flux / np.median(flux)
                light_curves.append(flux)
                print("    Loaded successfully.")
            else:
                print("    Too few points, skipping.")

        except Exception as e:
            print(f"    Error loading {target}: {e}")

    return light_curves

    """
    Download light curves from stars without known transiting planets.
    
    Parameters:
    -----------
    num_targets : int
        Number of non-transiting star light curves to download
    
    Returns:
    --------
    light_curves : list
        List of normalized light curve arrays
    """
    if not LIGHTKURVE_AVAILABLE:
        raise ImportError("lightkurve is required. Install with: pip install lightkurve")
    
    print("\nDownloading non-transit light curves...")
    light_curves = []
    
    # Search for quiet stars (few known planets)
    search_result = lk.search_lightcurve('KIC', mission='Kepler', author='Kepler')
    
    if len(search_result) > 0:
        # Sample random targets
        sample_size = min(num_targets, len(search_result))
        indices = np.random.choice(len(search_result), size=sample_size, replace=False)
        
        for idx in indices:
            try:
                lc = search_result[idx].download()
                if lc is None:
                    continue
                    
                flux = lc.sap_flux.value
                mask = np.isfinite(flux)
                flux = flux[mask]
                
                if len(flux) >= 100:
                    flux = flux / np.median(flux)
                    light_curves.append(flux)
                    print(f"  Loaded non-transit sample {len(light_curves)}/{num_targets}")
                    
            except Exception as e:
                continue
    
    return light_curves


def create_segments(light_curves, labels, segment_length=500, max_segments_per_curve=5):
    """
    Split long light curves into fixed-length segments for neural network input.
    
    Parameters:
    -----------
    light_curves : list
        List of variable-length light curves
    labels : list
        List of labels for each light curve
    segment_length : int
        Length of each segment
    max_segments_per_curve : int
        Maximum number of segments to extract from each curve
    
    Returns:
    --------
    X : numpy array
        Array of shape (n_segments, segment_length)
    y : numpy array
        Array of labels
    """
    X_segments = []
    y_segments = []
    
    for flux, label in zip(light_curves, labels):
        if len(flux) < segment_length:
            continue
        
        # Calculate number of segments
        n_possible = len(flux) // segment_length
        n_segments = min(n_possible, max_segments_per_curve)
        
        # Extract segments
        for i in range(n_segments):
            start = i * segment_length
            end = start + segment_length
            segment = flux[start:end]
            
            # Standardize segment
            segment = (segment - segment.mean()) / (segment.std() + 1e-8)
            
            X_segments.append(segment)
            y_segments.append(label)
    
    return np.array(X_segments), np.array(y_segments)


def load_nasa_dataset(num_transit_targets=20, num_non_transit_targets=20, 
                      segment_length=500, use_cache=True):
    """
    Load and prepare NASA Kepler dataset for training.
    
    Parameters:
    -----------
    num_transit_targets : int
        Number of confirmed exoplanet host stars to download
    num_non_transit_targets : int
        Number of non-transiting stars to download
    segment_length : int
        Length of each light curve segment
    use_cache : bool
        Whether to use cached data if available
    
    Returns:
    --------
    X : numpy array
        Training data of shape (n_samples, segment_length)
    y : numpy array
        Labels (1=transit, 0=no transit)
    """
    cache_file = 'nasa_kepler_cache.npz'
    
    # Try to load from cache
    if use_cache:
        try:
            print("Attempting to load cached NASA data...")
            data = np.load(cache_file)
            X, y = data['X'], data['y']
            print(f"Loaded cached data: {X.shape[0]} samples")
            return X, y
        except:
            print("No cache found, downloading fresh data...")
    
    # Known Kepler exoplanet host stars
    confirmed_planets = [
        'Kepler-10', 'Kepler-11', 'Kepler-20', 'Kepler-22', 'Kepler-62',
        'Kepler-69', 'Kepler-90', 'Kepler-138', 'Kepler-186', 'Kepler-296',
        'Kepler-442', 'Kepler-452', 'Kepler-1649', 'Kepler-1520', 'Kepler-444',
        'Kepler-79', 'Kepler-80', 'Kepler-102', 'Kepler-106', 'Kepler-238'
    ]
    
    # Limit to requested number
    transit_targets = confirmed_planets[:num_transit_targets]
    
    # Download transit data
    transit_curves, transit_labels = download_kepler_data(transit_targets)
    
    # Download non-transit data
    non_transit_curves = download_non_transit_data(num_non_transit_targets)
    non_transit_labels = [0] * len(non_transit_curves)
    
    # Combine all data
    all_curves = transit_curves + non_transit_curves
    all_labels = transit_labels + non_transit_labels
    
    print(f"\nTotal light curves downloaded: {len(all_curves)}")
    print(f"  With transits: {sum(all_labels)}")
    print(f"  Without transits: {len(all_labels) - sum(all_labels)}")
    
    # Create segments
    print(f"\nCreating {segment_length}-point segments...")
    X, y = create_segments(all_curves, all_labels, segment_length=segment_length)
    
    print(f"Final dataset shape: {X.shape}")
    print(f"  Samples with transits: {np.sum(y)}")
    print(f"  Samples without transits: {len(y) - np.sum(y)}")
    
    # Save cache
    try:
        np.savez(cache_file, X=X, y=y)
        print(f"Saved data to cache: {cache_file}")
    except:
        pass
    
    return X, y


# ============================================================================
# STEP 2: Fallback Synthetic Data (for testing when NASA data unavailable)
# ============================================================================

def generate_synthetic_light_curve(num_points=500, has_transit=False):
    """
    Generate synthetic light curve (fallback method).
    """
    light_curve = np.ones(num_points)
    
    if has_transit:
        transit_depth = np.random.uniform(0.01, 0.03)  # More realistic 1-3% dip
        transit_duration = np.random.randint(30, 80)
        transit_center = np.random.randint(num_points // 3, 2 * num_points // 3)
        
        for i in range(num_points):
            distance_from_center = abs(i - transit_center)
            if distance_from_center < transit_duration // 2:
                light_curve[i] -= transit_depth
            elif distance_from_center < transit_duration // 2 + 10:
                edge_distance = distance_from_center - transit_duration // 2
                smooth_factor = 1 - (edge_distance / 10)
                light_curve[i] -= transit_depth * smooth_factor
    
    noise_level = 0.001
    noise = np.random.normal(0, noise_level, num_points)
    light_curve += noise
    
    return light_curve


def generate_synthetic_dataset(num_samples=1000, num_points=500):
    """
    Generate synthetic dataset (fallback method).
    """
    print("\nGenerating synthetic dataset (fallback mode)...")
    X = np.zeros((num_samples, num_points))
    y = np.zeros(num_samples)
    
    for i in range(num_samples):
        has_transit = (i < num_samples // 2)
        X[i] = generate_synthetic_light_curve(num_points, has_transit)
        y[i] = 1 if has_transit else 0
    
    indices = np.random.permutation(num_samples)
    X = X[indices]
    y = y[indices]
    
    # Normalize
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    
    return X, y


# ============================================================================
# STEP 3: Build Neural Network
# ============================================================================

def build_model(input_size):
    """
    Build neural network for binary classification.
    """
    model = keras.Sequential([
        keras.layers.Input(shape=(input_size,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# ============================================================================
# STEP 4: Training
# ============================================================================

def train_model(model, X_train, y_train, X_val, y_val, epochs=30, batch_size=32):
    """
    Train the neural network model.
    """
    print("\n" + "="*60)
    print("TRAINING THE MODEL")
    print("="*60)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    return history


# ============================================================================
# STEP 5: Visualization
# ============================================================================

def plot_sample_light_curves(X, y, num_samples=4, filename='nasa_sample_light_curves.png'):
    """
    Plot example light curves.
    """
    fig, axes = plt.subplots(2, num_samples // 2, figsize=(15, 6))
    fig.suptitle('Sample Light Curves from NASA Kepler Data', fontsize=16, fontweight='bold')
    
    transit_indices = np.where(y == 1)[0]
    no_transit_indices = np.where(y == 0)[0]
    
    for i in range(num_samples // 2):
        if i < len(transit_indices):
            idx = transit_indices[i]
            axes[0, i].plot(X[idx], linewidth=1, color='darkblue')
            axes[0, i].set_title(f'With Transit (Label=1)', fontsize=10)
            axes[0, i].set_xlabel('Time Point')
            axes[0, i].set_ylabel('Normalized Flux')
            axes[0, i].grid(True, alpha=0.3)
    
    for i in range(num_samples // 2):
        if i < len(no_transit_indices):
            idx = no_transit_indices[i]
            axes[1, i].plot(X[idx], linewidth=1, color='darkgreen')
            axes[1, i].set_title(f'Without Transit (Label=0)', fontsize=10)
            axes[1, i].set_xlabel('Time Point')
            axes[1, i].set_ylabel('Normalized Flux')
            axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\nSample light curves saved to '{filename}'")
    plt.close()


def plot_training_history(history, filename='nasa_training_history.png'):
    """
    Plot training history.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Model Loss Over Training', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Model Accuracy Over Training', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Training history plot saved to '{filename}'")
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function.
    """
    print("="*60)
    print("EXOPLANET TRANSIT DETECTION - NASA KEPLER DATA")
    print("="*60)
    
    # Set random seed
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Parameters
    NUM_POINTS = 500
    EPOCHS = 30
    BATCH_SIZE = 32
    USE_NASA_DATA = True  # Set to False to use synthetic data
    
    # Step 1: Load dataset
    print("\n" + "="*60)
    print("STEP 1: LOADING DATASET")
    print("="*60)
    
    if USE_NASA_DATA and LIGHTKURVE_AVAILABLE:
        try:
            print("Using REAL NASA Kepler data from MAST archive...")
            X, y = load_nasa_dataset(
                num_transit_targets=15,
                num_non_transit_targets=15,
                segment_length=NUM_POINTS,
                use_cache=True
            )
        except Exception as e:
            print(f"\nError loading NASA data: {str(e)}")
            print("Falling back to synthetic data...")
            X, y = generate_synthetic_dataset(1000, NUM_POINTS)
    else:
        if not LIGHTKURVE_AVAILABLE:
            print("lightkurve not available. Install with: pip install lightkurve")
        print("Using synthetic data...")
        X, y = generate_synthetic_dataset(1000, NUM_POINTS)
    
    print(f"\nDataset loaded successfully!")
    print(f"  Shape: {X.shape}")
    print(f"  Samples with transits: {int(np.sum(y))}")
    print(f"  Samples without transits: {int(len(y) - np.sum(y))}")
    
    # Visualize samples
    print("\nGenerating sample visualizations...")
    plot_sample_light_curves(X, y)
    
    # Step 2: Split dataset
    print("\n" + "="*60)
    print("STEP 2: SPLITTING DATASET")
    print("="*60)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)}")
    
    # Step 3: Build model
    print("\n" + "="*60)
    print("STEP 3: BUILDING NEURAL NETWORK")
    print("="*60)
    
    model = build_model(NUM_POINTS)
    model.summary()
    
    # Step 4: Train model
    history = train_model(model, X_train, y_train, X_val, y_val, 
                         epochs=EPOCHS, batch_size=BATCH_SIZE)
    
    # Step 5: Evaluate
    print("\n" + "="*60)
    print("STEP 4: FINAL EVALUATION")
    print("="*60)
    
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    
    print(f"\nFinal Training Accuracy: {train_acc:.4f}")
    print(f"Final Validation Accuracy: {val_acc:.4f}")
    
    # Visualize training
    print("\nGenerating training history plots...")
    plot_training_history(history)
    
    # Save model
    model.save('exoplanet_nasa_model.keras')
    print("\n" + "="*60)
    print("Model saved to 'exoplanet_nasa_model.keras'")
    print("="*60)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  1. nasa_sample_light_curves.png - Light curve examples")
    print("  2. nasa_training_history.png - Training metrics")
    print("  3. exoplanet_nasa_model.keras - Trained model")
    if USE_NASA_DATA:
        print("  4. nasa_kepler_cache.npz - Cached NASA data")
    
    print("\n" + "="*60)
    print("DATA SOURCE: Real NASA Kepler Mission Data" if USE_NASA_DATA and LIGHTKURVE_AVAILABLE else "DATA SOURCE: Synthetic Data")
    print("="*60)


if __name__ == "__main__":
    main()