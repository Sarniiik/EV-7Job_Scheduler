from job_scheduler.evaluator import evaluate_schedule
import pytest

def test_evaluate_schedule_example():
    # توالی نمونه با ۳ کار اول [2, 4, 5]
    schedule = [2, 4, 5, 1, 3, 6, 7]
    
    completion_times, total_cost, fitness = evaluate_schedule(schedule)
    
    # ۱. بررسی زمان‌های اتمام ۳ کار اول 
    assert completion_times[0] == 7   # C_1 برای کار 2
    assert completion_times[1] == 18  # C_2 برای کار 4
    assert completion_times[2] == 30  # C_3 برای کار 5
    
    # ۲. بررسی کل لیست زمان‌های اتمام
    assert completion_times == [7, 18, 30, 49, 70, 88, 101]
    
    # ۳. بررسی هزینه کل T(X)
    assert total_cost == 2081
    
    # ۴. بررسی مقدار فیتنس
    assert fitness == pytest.approx(1.0 / 2081)

def test_invalid_schedule():
    # تست تابع با جایگشت نامعتبر (مثلاً تکرار کار یا خارج از بازه)
    invalid_schedule = [1, 2, 3, 4, 5, 6, 6]
    with pytest.raises(ValueError):
        evaluate_schedule(invalid_schedule)
