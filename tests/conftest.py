"""Shared fixtures: a small synthetic frame with the same schema as the IBM HR data."""
import numpy as np
import pandas as pd
import pytest

from src.pipeline import REQUIRED_COLUMNS, clean_data


def make_hr_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    job_level = rng.integers(1, 6, n)
    overtime = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    leave_probability = np.where(overtime == "Yes", 0.35, 0.10)
    attrition = np.where(rng.random(n) < leave_probability, "Yes", "No")
    frame = pd.DataFrame(
        {
            "Age": rng.integers(18, 61, n),
            "Attrition": attrition,
            "BusinessTravel": rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], n),
            "DailyRate": rng.integers(100, 1500, n),
            "Department": rng.choice(["Sales", "Research & Development", "Human Resources"], n),
            "DistanceFromHome": rng.integers(1, 30, n),
            "Education": rng.integers(1, 6, n),
            "EducationField": rng.choice(
                ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"], n
            ),
            "EmployeeCount": 1,
            "EmployeeNumber": np.arange(1, n + 1),
            "EnvironmentSatisfaction": rng.integers(1, 5, n),
            "Gender": rng.choice(["Male", "Female"], n),
            "HourlyRate": rng.integers(30, 101, n),
            "JobInvolvement": rng.integers(1, 5, n),
            "JobLevel": job_level,
            "JobRole": rng.choice(
                ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager"], n
            ),
            "JobSatisfaction": rng.integers(1, 5, n),
            "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n),
            "MonthlyIncome": job_level * 2500 + rng.integers(0, 1500, n),
            "MonthlyRate": rng.integers(2000, 27000, n),
            "NumCompaniesWorked": rng.integers(0, 10, n),
            "Over18": "Y",
            "OverTime": overtime,
            "PercentSalaryHike": rng.integers(11, 26, n),
            "PerformanceRating": rng.integers(3, 5, n),
            "RelationshipSatisfaction": rng.integers(1, 5, n),
            "StandardHours": 80,
            "StockOptionLevel": rng.integers(0, 4, n),
            "TotalWorkingYears": rng.integers(0, 41, n),
            "TrainingTimesLastYear": rng.integers(0, 7, n),
            "WorkLifeBalance": rng.integers(1, 5, n),
            "YearsAtCompany": rng.integers(0, 41, n),
            "YearsInCurrentRole": rng.integers(0, 19, n),
            "YearsSinceLastPromotion": rng.integers(0, 16, n),
            "YearsWithCurrManager": rng.integers(0, 18, n),
        }
    )
    return frame[REQUIRED_COLUMNS]


@pytest.fixture
def hr_raw():
    return make_hr_frame()


@pytest.fixture
def hr_clean(hr_raw):
    return clean_data(hr_raw)


@pytest.fixture
def hr_csv(tmp_path, hr_raw):
    path = tmp_path / "hr.csv"
    hr_raw.to_csv(path, index=False)
    return path
