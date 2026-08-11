import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


FAULTS = [
    "Noise",
    "DC Offset",
    "IQ Imbalance",
    "Clipping",
    "Frequency Offset",
    "Fading",
    "Interference"
]


# ============================================================
# SYNTHETIC RF SIGNAL GENERATOR
# ============================================================

def generate_signal(n=256, faults=None, rng=None):

    if rng is None:
        rng = np.random.default_rng()

    faults = set(faults or [])

    # QPSK-like baseband signal
    symbols = (
        rng.choice([-1, 1], n)
        + 1j * rng.choice([-1, 1], n)
    )

    x = symbols / np.sqrt(2)

    # Small normal receiver noise
    x += (
        rng.normal(0, 0.05, n)
        + 1j * rng.normal(0, 0.05, n)
    ) / np.sqrt(2)

    # --------------------------------------------------------
    # FADING / MULTIPATH
    # --------------------------------------------------------

    if "Fading" in faults:

        x = (
            0.75 * x
            + 0.35 * np.roll(x, 2)
            * np.exp(1j * 0.5)
        )

    # --------------------------------------------------------
    # FREQUENCY OFFSET
    # --------------------------------------------------------

    if "Frequency Offset" in faults:

        freq_offset = rng.uniform(0.02, 0.12)

        x *= np.exp(
            1j
            * 2
            * np.pi
            * freq_offset
            * np.arange(n)
        )

    # --------------------------------------------------------
    # IQ IMBALANCE
    # --------------------------------------------------------

    if "IQ Imbalance" in faults:

        gain_i = rng.uniform(1.2, 1.5)
        gain_q = rng.uniform(0.7, 0.95)
        phase_error = rng.uniform(0.03, 0.12)

        I = x.real * gain_i

        Q = (
            x.imag * gain_q
            + np.sin(phase_error) * x.real
        )

        x = I + 1j * Q

    # --------------------------------------------------------
    # DC OFFSET
    # --------------------------------------------------------

    if "DC Offset" in faults:

        x += (
            rng.uniform(0.3, 0.7)
            + 1j * rng.uniform(-0.2, 0.2)
        )

    # --------------------------------------------------------
    # INTERFERENCE
    # --------------------------------------------------------

    if "Interference" in faults:

        t = np.arange(n)

        interference_freq = rng.uniform(
            0.15,
            0.4
        )

        interference = (
            0.6
            * np.exp(
                1j
                * (
                    2
                    * np.pi
                    * interference_freq
                    * t
                    + rng.uniform(0, 2 * np.pi)
                )
            )
        )

        x += interference

    # --------------------------------------------------------
    # NOISE
    # --------------------------------------------------------

    if "Noise" in faults:

        x += (
            rng.normal(0, 0.45, n)
            + 1j * rng.normal(0, 0.45, n)
        ) / np.sqrt(2)

    # --------------------------------------------------------
    # CLIPPING
    # --------------------------------------------------------

    if "Clipping" in faults:

        threshold = rng.uniform(
            0.65,
            0.95
        )

        x = (
            np.clip(
                x.real,
                -threshold,
                threshold
            )
            +
            1j
            * np.clip(
                x.imag,
                -threshold,
                threshold
            )
        )

    return x


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(x):

    I = x.real
    Q = x.imag

    magnitude = np.abs(x)

    phase = np.unwrap(
        np.angle(x)
    )

    phase_difference = np.angle(
        x[1:]
        * np.conj(x[:-1])
    )

    spectrum = np.abs(
        np.fft.fftshift(
            np.fft.fft(x)
        )
    ) ** 2

    spectrum /= (
        spectrum.sum()
        + 1e-12
    )

    if (
        I.std() > 1e-8
        and Q.std() > 1e-8
    ):
        iq_correlation = np.corrcoef(
            I,
            Q
        )[0, 1]

    else:

        iq_correlation = 0

    features = [

        # I/Q statistics
        I.mean(),
        Q.mean(),

        I.std(),
        Q.std(),

        # Magnitude
        magnitude.mean(),
        magnitude.std(),
        magnitude.max(),

        np.mean(
            magnitude ** 2
        ),

        # Higher-order statistics
        np.mean(
            magnitude ** 4
        )
        /
        (
            np.mean(
                magnitude ** 2
            ) ** 2
            + 1e-12
        ),

        # IQ relationship
        iq_correlation,

        # Phase behavior
        np.mean(
            np.abs(
                phase_difference
            )
        ),

        np.std(
            phase_difference
        ),

        # Frequency-domain features
        spectrum.max(),

        np.sum(
            spectrum ** 2
        ),

        # DC-related features
        np.abs(
            np.mean(x)
        ),

        np.abs(
            np.mean(
                x ** 2
            )
        ),

        # Clipping-related features
        np.max(
            np.abs(I)
        )
        /
        (
            I.std()
            + 1e-12
        ),

        np.max(
            np.abs(Q)
        )
        /
        (
            Q.std()
            + 1e-12
        ),

        # Peak-to-median
        np.quantile(
            magnitude,
            0.95
        )
        /
        (
            np.quantile(
                magnitude,
                0.5
            )
            + 1e-12
        )
    ]

    return np.array(
        features,
        dtype=np.float32
    )


# ============================================================
# DATASET GENERATION
# ============================================================

print("\nGenerating synthetic RF dataset...\n")

rng = np.random.default_rng(42)

X = []
Y = []

NUM_SAMPLES = 8000

for i in range(NUM_SAMPLES):

    # 10% healthy signals
    if rng.random() < 0.10:

        faults = []

    else:

        # Multiple faults allowed
        number_of_faults = int(
            rng.integers(1, 4)
        )

        faults = list(
            rng.choice(
                FAULTS,
                size=number_of_faults,
                replace=False
            )
        )

    signal = generate_signal(
        n=256,
        faults=faults,
        rng=rng
    )

    features = extract_features(
        signal
    )

    labels = [
        int(
            fault in faults
        )
        for fault in FAULTS
    ]

    X.append(features)
    Y.append(labels)


X = np.array(X)
Y = np.array(Y)


print("Dataset shape:")
print("X:", X.shape)
print("Y:", Y.shape)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42
)


# ============================================================
# MULTI-LABEL RANDOM FOREST
# ============================================================

base_model = RandomForestClassifier(

    n_estimators=250,

    min_samples_leaf=2,

    random_state=42,

    n_jobs=-1
)


model = MultiOutputClassifier(
    base_model
)


print("\nTraining multi-label Random Forest...\n")

model.fit(
    X_train,
    Y_train
)


# ============================================================
# EVALUATION
# ============================================================

predictions = model.predict(
    X_test
)


print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================\n")


for i, fault in enumerate(FAULTS):

    print(
        f"\n{fault}"
    )

    print(
        classification_report(
            Y_test[:, i],
            predictions[:, i],
            zero_division=0
        )
    )


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    "rf_multilabel_model.joblib"
)


joblib.dump(
    FAULTS,
    "fault_labels.joblib"
)


print("\n================================")
print("MODEL SAVED")
print("================================")

print(
    "rf_multilabel_model.joblib"
)

print(
    "fault_labels.joblib"
)

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(

    page_title="AI RF Signal Diagnostics",

    page_icon="📡",

    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

MODEL_FILE = "rf_multilabel_model.joblib"

LABEL_FILE = "fault_labels.joblib"


@st.cache_resource
def load_model():

    model = joblib.load(
        MODEL_FILE
    )

    labels = joblib.load(
        LABEL_FILE
    )

    return model, labels


model, FAULTS = load_model()


# ============================================================
# TITLE
# ============================================================

st.title(
    "📡 AI-Based RF Signal Quality & Multi-Fault Diagnosis"
)

st.write(
    "Machine-learning based RF signal analysis from complex I/Q samples."
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "Signal Input"
)


input_mode = st.sidebar.radio(

    "Input source",

    [
        "Demo Signal",
        "Upload CSV"
    ]
)


threshold = st.sidebar.slider(

    "Fault detection threshold",

    min_value=0.30,

    max_value=0.80,

    value=0.50,

    step=0.05
)


# ============================================================
# SIGNAL GENERATOR
# ============================================================

def generate_demo_signal():

    rng = np.random.default_rng(10)

    n = 256

    # Intentionally create a MULTI-FAULT signal
    faults = [
        "Noise",
        "DC Offset",
        "IQ Imbalance"
    ]

    symbols = (

        rng.choice(
            [-1, 1],
            n
        )

        +

        1j
        *
        rng.choice(
            [-1, 1],
            n
        )
    )

    x = symbols / np.sqrt(2)


    # Noise

    x += (

        rng.normal(
            0,
            0.45,
            n
        )

        +

        1j
        *
        rng.normal(
            0,
            0.45,
            n
        )

    ) / np.sqrt(2)


    # DC offset

    x += (
        0.5
        +
        0.15j
    )


    # IQ imbalance

    I = x.real * 1.3

    Q = x.imag * 0.82

    x = I + 1j * Q


    return x


# ============================================================
# CSV LOADER
# ============================================================

def load_csv_signal(
    uploaded_file
):

    df = pd.read_csv(
        uploaded_file
    )

    i_columns = [
        c for c in df.columns
        if c.lower().startswith("i_")
    ]

    q_columns = [
        c for c in df.columns
        if c.lower().startswith("q_")
    ]


    if len(i_columns) > 0 and len(q_columns) > 0:

        i_columns = sorted(
            i_columns
        )

        q_columns = sorted(
            q_columns
        )

        I = df[
            i_columns
        ].iloc[0].values

        Q = df[
            q_columns
        ].iloc[0].values


    elif (
        "I" in df.columns
        and
        "Q" in df.columns
    ):

        I = df[
            "I"
        ].values

        Q = df[
            "Q"
        ].values


    else:

        raise ValueError(

            "CSV must contain I_000...I_N "
            "and Q_000...Q_N columns."
        )


    n = min(
        len(I),
        len(Q)
    )

    I = np.asarray(
        I[:n],
        dtype=float
    )

    Q = np.asarray(
        Q[:n],
        dtype=float
    )

    return I + 1j * Q


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(x):

    I = x.real

    Q = x.imag

    magnitude = np.abs(x)

    phase = np.unwrap(
        np.angle(x)
    )

    phase_difference = np.angle(
        x[1:]
        *
        np.conj(
            x[:-1]
        )
    )

    spectrum = np.abs(

        np.fft.fftshift(
            np.fft.fft(x)
        )

    ) ** 2

    spectrum /= (
        spectrum.sum()
        +
        1e-12
    )


    if (
        I.std() > 1e-8
        and
        Q.std() > 1e-8
    ):

        iq_correlation = np.corrcoef(
            I,
            Q
        )[0, 1]

    else:

        iq_correlation = 0


    features = [

        I.mean(),
        Q.mean(),

        I.std(),
        Q.std(),

        magnitude.mean(),
        magnitude.std(),
        magnitude.max(),

        np.mean(
            magnitude ** 2
        ),

        np.mean(
            magnitude ** 4
        )
        /
        (
            np.mean(
                magnitude ** 2
            ) ** 2
            +
            1e-12
        ),

        iq_correlation,

        np.mean(
            np.abs(
                phase_difference
            )
        ),

        np.std(
            phase_difference
        ),

        spectrum.max(),

        np.sum(
            spectrum ** 2
        ),

        np.abs(
            np.mean(x)
        ),

        np.abs(
            np.mean(
                x ** 2
            )
        ),

        np.max(
            np.abs(I)
        )
        /
        (
            I.std()
            +
            1e-12
        ),

        np.max(
            np.abs(Q)
        )
        /
        (
            Q.std()
            +
            1e-12
        ),

        np.quantile(
            magnitude,
            0.95
        )
        /
        (
            np.quantile(
                magnitude,
                0.5
            )
            +
            1e-12
        )
    ]

    return np.array(
        features,
        dtype=np.float32
    )


# ============================================================
# GET SIGNAL
# ============================================================

if input_mode == "Demo Signal":

    signal = generate_demo_signal()

    st.sidebar.success(
        "Demo multi-fault signal loaded"
    )

else:

    uploaded_file = st.sidebar.file_uploader(

        "Upload RF I/Q CSV",

        type=["csv"]
    )

    if uploaded_file is None:

        st.info(
            "Upload an I/Q CSV file or select Demo Signal."
        )

        st.stop()

    try:

        signal = load_csv_signal(
            uploaded_file
        )

    except Exception as e:

        st.error(
            str(e)
        )

        st.stop()


# ============================================================
# NORMALIZE DISPLAY SIGNAL
# ============================================================

I = signal.real

Q = signal.imag

N = len(signal)

samples = np.arange(N)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

features = extract_features(
    signal
)


# ============================================================
# MULTI-LABEL PREDICTION
# ============================================================

probabilities = []

for estimator in model.estimators_:

    probability = estimator.predict_proba(

        features.reshape(
            1,
            -1
        )

    )[0, 1]

    probabilities.append(
        probability
    )


probabilities = np.array(
    probabilities
)


# ============================================================
# DETECTED FAULTS
# ============================================================

detected_faults = [

    FAULTS[i]

    for i, probability
    in enumerate(probabilities)

    if probability >= threshold
]


# ============================================================
# TOP METRICS
# ============================================================

st.subheader(
    "Signal Overview"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Samples",
        N
    )


with col2:

    st.metric(
        "Mean Amplitude",
        f"{np.mean(np.abs(signal)):.3f}"
    )


with col3:

    st.metric(
        "I Mean",
        f"{np.mean(I):.3f}"
    )


with col4:

    st.metric(
        "Q Mean",
        f"{np.mean(Q):.3f}"
    )


# ============================================================
# SIGNAL VISUALIZATION
# ============================================================

st.subheader(
    "Interactive Signal Analysis"
)


col1, col2 = st.columns(2)


# ------------------------------------------------------------
# I/Q WAVEFORM
# ------------------------------------------------------------

with col1:

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=samples,

            y=I,

            mode="lines",

            name="I"
        )
    )

    fig.add_trace(

        go.Scatter(

            x=samples,

            y=Q,

            mode="lines",

            name="Q"
        )
    )

    fig.update_layout(

        title="I/Q Waveform",

        xaxis_title="Sample",

        yaxis_title="Amplitude",

        height=300,

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        ),

        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ------------------------------------------------------------
# CONSTELLATION
# ------------------------------------------------------------

with col2:

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=I,

            y=Q,

            mode="markers",

            marker=dict(
                size=6
            ),

            name="I/Q samples"
        )
    )

    fig.update_layout(

        title="I/Q Constellation",

        xaxis_title="In-Phase",

        yaxis_title="Quadrature",

        height=300,

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        ),

        xaxis=dict(
            zeroline=True
        ),

        yaxis=dict(
            zeroline=True
        )
    )

    st.plotly_chart(

        fig,

        use_container_width=True
    )


# ============================================================
# FREQUENCY DOMAIN
# ============================================================

col1, col2 = st.columns(2)


with col1:

    fft = np.fft.fftshift(
        np.fft.fft(signal)
    )

    magnitude = np.abs(
        fft
    )

    frequency = np.linspace(
        -0.5,
        0.5,
        len(fft)
    )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=frequency,

            y=magnitude,

            mode="lines",

            name="Spectrum"
        )
    )

    fig.update_layout(

        title="Frequency Spectrum",

        xaxis_title="Normalized Frequency",

        yaxis_title="Magnitude",

        height=300,

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )
    )

    st.plotly_chart(

        fig,

        use_container_width=True
    )


# ============================================================
# SPECTROGRAM
# ============================================================

with col2:

    window = 32

    hop = 8

    spectrogram = []

    for start in range(
        0,
        N - window + 1,
        hop
    ):

        segment = signal[
            start:start + window
        ]

        spectrum = np.abs(
            np.fft.fftshift(
                np.fft.fft(
                    segment
                )
            )
        )

        spectrogram.append(
            spectrum
        )

    spectrogram = np.array(
        spectrogram
    )

    fig = go.Figure(

        data=go.Heatmap(

            z=spectrogram,

            colorscale="Viridis"
        )
    )

    fig.update_layout(

        title="Time-Frequency Spectrogram",

        xaxis_title="Frequency Bin",

        yaxis_title="Time Window",

        height=300,

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )
    )

    st.plotly_chart(

        fig,

        use_container_width=True
    )


# ============================================================
# AI DIAGNOSIS
# ============================================================

st.subheader(
    "🤖 AI Multi-Fault Diagnosis"
)


if len(detected_faults) == 0:

    st.success(
        "No significant fault detected — signal appears healthy."
    )

else:

    st.error(

        "Detected faults: "
        +
        " + ".join(
            detected_faults
        )
    )


# ============================================================
# PROBABILITY TABLE
# ============================================================

results = pd.DataFrame({

    "Fault": FAULTS,

    "Probability": probabilities,

    "Status": [

        "🔴 Detected"
        if p >= threshold
        else "🟢 Normal"

        for p in probabilities

    ]

})


results[
    "Probability"
] = results[
    "Probability"
].apply(
    lambda x: f"{x * 100:.1f}%"
)


st.dataframe(

    results,

    use_container_width=True,

    hide_index=True
)


# ============================================================
# PROBABILITY BAR CHART
# ============================================================

fig = go.Figure()

fig.add_trace(

    go.Bar(

        x=FAULTS,

        y=probabilities * 100,

        text=[
            f"{p * 100:.0f}%"
            for p in probabilities
        ],

        textposition="auto"
    )
)


fig.add_hline(

    y=threshold * 100,

    line_dash="dash",

    annotation_text="Detection threshold"
)


fig.update_layout(

    title="Fault Probability",

    yaxis_title="Probability (%)",

    yaxis_range=[0, 100],

    height=350,

    margin=dict(
        l=20,
        r=20,
        t=50,
        b=80
    )
)


st.plotly_chart(

    fig,

    use_container_width=True
)


# ============================================================
# ENGINEERING RECOMMENDATION
# ============================================================

st.subheader(
    "🛠 Engineering Recommendation"
)


recommendations = {

    "Noise":
        "Increase receiver SNR, inspect shielding, grounding and amplifier gain.",

    "DC Offset":
        "Check LO leakage, mixer/baseband DC offset and apply DC blocking/high-pass filtering.",

    "IQ Imbalance":
        "Calibrate I/Q gain and phase mismatch in the RF/baseband chain.",

    "Clipping":
        "Reduce receiver gain or input power and check ADC dynamic range.",

    "Frequency Offset":
        "Check oscillator accuracy, carrier synchronization and frequency correction.",

    "Fading":
        "Investigate multipath propagation; consider equalization, diversity or channel estimation.",

    "Interference":
        "Inspect adjacent-channel/interferer power and consider filtering or frequency planning."
}


if detected_faults:

    for fault in detected_faults:

        st.warning(

            f"**{fault}:** "
            +
            recommendations[fault]
        )

else:

    st.success(
        "No immediate corrective action required."
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

with st.expander(
    "Model Information"
):

    st.write(
        """
        **Model:** Multi-Output Random Forest

        **Task:** Multi-label RF fault classification

        **Input:** Complex I/Q samples

        **Features:** Time-domain, amplitude, phase,
        I/Q correlation and frequency-domain statistics

        **Output:** Independent probability for each RF fault

        A signal can simultaneously contain multiple faults.
        """
    )