SafeDrive AI - Real-Time Driver Drowsiness Detection
Dong-Eui University, Intelligent Computing / Machine Learning
Neupane Kulraj (20243294), Makhmadaminov Nurbek (20243286), Hossain Rifat (20243232)

1_Final_Presentation_Slides.pdf    final slides (print-friendly, 17 slides)
2_Source_Code/                     source code and implementation files (see Drowsiness_Detection/README.md)
3_Final_Project_Report_IEEE.pdf    final project report, IEEE format
4_Poster_A1.pdf                    poster (A1)
extras/                            editable sources: projector (dark) slides, poster .pptx, report LaTeX source, 2-per-page handout

To run: open Command Prompt in 2_Source_Code\Drowsiness_Detection, then
  pip install -r requirements.txt
  python tests\validate.py            (camera-free checks, expect ALL PASS)
  python -u demo_states.py            (live monitor)
