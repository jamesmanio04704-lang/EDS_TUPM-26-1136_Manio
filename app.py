import json
import os
import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    send_from_directory,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from flask_wtf.csrf import CSRFProtect

from analysis.pipeline import PipelineError, run_full_pipeline
from analysis.visualizer import build_all_visualizations
from forms import ActionForm, LoginForm, RegistrationForm
from models import User, db

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-change-this-secret-key-aim03")
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'research_users.db')}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)

db.init_app(app)
csrf = CSRFProtect(app)

login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to access the protected AIM-03 research dashboard."
login_manager.login_message_category = "warning"
login_manager.init_app(app)


@login_manager.user_loader
def load_user(user_id: str):
    return db.session.get(User, int(user_id))


def load_cached_summary() -> dict | None:
    summary_path = os.path.join(BASE_DIR, "outputs", "tables", "analysis_summary.json")
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_outputs_exist() -> dict | None:
    summary = load_cached_summary()
    static_check = os.path.join(BASE_DIR, "outputs", "static", "static_1_scatter_current_temp.png")
    anim_check = os.path.join(BASE_DIR, "outputs", "animations", "anim_1_plotly_thermal_progression.html")

    if summary is None or not os.path.exists(static_check) or not os.path.exists(anim_check):
        raw_path = os.path.join(BASE_DIR, "data", "measures_v2.csv")
        clean_path = os.path.join(BASE_DIR, "data", "cleaned_motor_subset.csv")
        tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
        summary = run_full_pipeline(raw_path, clean_path, tables_dir)
        build_all_visualizations(clean_path)
    return summary


@app.route("/")
def home():
    logout_form = ActionForm()
    return render_template("home.html", logout_form=logout_form)


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegistrationForm()
    if form.validate_on_submit():
        existing_user = User.query.filter_by(email=form.email.data.lower().strip()).first()
        if existing_user:
            flash("An account with this email already exists. Please sign in instead.", "danger")
            return render_template("register.html", form=form)

        new_user = User(
            full_name=form.full_name.data.strip(),
            email=form.email.data.lower().strip(),
        )
        new_user.set_password(form.password.data)
        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful! Please sign in with your new credentials.", "success")
        return redirect(url_for("login"))

    return render_template("register.html", form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data.lower().strip()).first()
        if user and user.check_password(form.password.data):
            login_user(user)
            flash(f"Welcome back, {user.full_name}.", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password. Please verify your credentials.", "danger")

    return render_template("login.html", form=form)


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return render_template("logout.html")


@app.route("/dashboard")
@login_required
def dashboard():
    refresh_form = ActionForm()
    logout_form = ActionForm()
    try:
        summary = ensure_outputs_exist()
    except PipelineError as exc:
        flash(f"Pipeline Validation Error: {exc}", "danger")
        summary = None

    return render_template(
        "dashboard.html",
        summary=summary,
        refresh_form=refresh_form,
        logout_form=logout_form,
    )


@app.route("/run-analysis", methods=["POST"])
@login_required
def run_analysis():
    form = ActionForm()
    if not form.validate_on_submit():
        flash("Invalid CSRF token. Please refresh the page and try again.", "danger")
        return redirect(url_for("dashboard"))

    try:
        raw_path = os.path.join(BASE_DIR, "data", "measures_v2.csv")
        clean_path = os.path.join(BASE_DIR, "data", "cleaned_motor_subset.csv")
        tables_dir = os.path.join(BASE_DIR, "outputs", "tables")

        summary = run_full_pipeline(raw_path, clean_path, tables_dir)
        build_all_visualizations(clean_path)
        flash(
            f"Pipeline executed successfully in {summary['execution_time_ms']} ms "
            f"({summary['cleaning']['final_clean_rows']} cleaned observations).",
            "success",
        )
    except PipelineError as exc:
        flash(f"Data Processing Error: {exc}", "danger")
    except Exception as exc:
        flash(f"Unexpected Error during pipeline execution: {exc}", "danger")

    return redirect(url_for("dashboard"))


@app.route("/dataset")
@login_required
def dataset_view():
    logout_form = ActionForm()
    summary = ensure_outputs_exist()
    clean_path = os.path.join(BASE_DIR, "data", "cleaned_motor_subset.csv")

    preview_rows = []
    columns = []
    if os.path.exists(clean_path):
        df_preview = pd.read_csv(clean_path).head(25)
        columns = list(df_preview.columns)
        preview_rows = df_preview.round(3).to_dict(orient="records")

    return render_template(
        "dataset.html",
        summary=summary,
        columns=columns,
        preview_rows=preview_rows,
        logout_form=logout_form,
    )


@app.route("/about")
@login_required
def about():
    logout_form = ActionForm()
    summary = load_cached_summary()
    return render_template("about.html", summary=summary, logout_form=logout_form)


@app.route("/protected-outputs/static/<path:filename>")
@login_required
def serve_protected_static(filename: str):
    allowed = {
        "static_1_scatter_current_temp.png",
        "static_2_boxplot_load_groups.png",
        "static_3_correlation_heatmap.png",
    }
    if filename not in allowed:
        abort(404)
    return send_from_directory(os.path.join(BASE_DIR, "outputs", "static"), filename)


@app.route("/protected-outputs/animations/<path:filename>")
@login_required
def serve_protected_animation(filename: str):
    allowed = {
        "anim_1_plotly_thermal_progression.html",
        "anim_2_matplotlib_thermal_curve.html",
    }
    if filename not in allowed:
        abort(404)
    return send_from_directory(os.path.join(BASE_DIR, "outputs", "animations"), filename)


with app.app_context():
    db.create_all()

if __name__ == "__main__":
    app.run(debug=True)