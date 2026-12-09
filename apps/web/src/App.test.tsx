import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect } from 'vitest';
import App, { APP_NAME } from './App';

describe('CricLens Web App', () => {
  it('renders application title with canonical constant', () => {
    render(<App />);
    expect(screen.getByText(APP_NAME)).toBeInTheDocument();
    expect(screen.getByText(/Smartphone Biomechanical Cover Drive Coaching/i)).toBeInTheDocument();
  });

  it('displays the capture protocol guidance checklist', () => {
    render(<App />);
    expect(screen.getByText(/90° Perpendicular Side-On/i)).toBeInTheDocument();
    expect(screen.getByText(/Tripod at Hip Height/i)).toBeInTheDocument();
    expect(screen.getByText(/4.5m - 6.0m Distance/i)).toBeInTheDocument();
  });

  it('renders the 5 cricket stroke phases in the interactive timeline', () => {
    render(<App />);
    expect(screen.getByTestId('phase-stance')).toBeInTheDocument();
    expect(screen.getByTestId('phase-backlift')).toBeInTheDocument();
    expect(screen.getByTestId('phase-stride')).toBeInTheDocument();
    expect(screen.getByTestId('phase-impact')).toBeInTheDocument();
    expect(screen.getByTestId('phase-follow_through')).toBeInTheDocument();
  });

  it('changes active phase when a timeline segment is clicked', () => {
    render(<App />);
    const strideBtn = screen.getByTestId('phase-stride');
    fireEvent.click(strideBtn);
    expect(strideBtn).toHaveClass('active');
  });

  it('renders coach rubric feedback cards with actionable drill cues', () => {
    render(<App />);
    expect(screen.getByTestId('card-insufficient_front_knee_flexion')).toBeInTheDocument();
    expect(screen.getByText(/Fault Detected/i)).toBeInTheDocument();
    expect(screen.getByText(/Bend your front knee and lean your weight into the shot/i)).toBeInTheDocument();
  });

  it('allows loading benchmark sample and renders overall score', () => {
    render(<App />);
    expect(screen.getByText(/Proficient \(82.0 \/ 100\)/i)).toBeInTheDocument();
  });
});
