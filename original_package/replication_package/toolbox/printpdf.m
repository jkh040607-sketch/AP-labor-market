function filename = printpdf(fig, name)
% printpdf Prints a figure to PDF with formatting exactly as shown on screen.

% Ensure figure is rendered fully before export
drawnow;

% Create full filename
filename = [name, '.pdf'];

% Set up export options
opts = {'ContentType', 'vector', 'BackgroundColor', 'none'};

% Add append option if specified
if nargin == 3 && append
    opts = [opts, {'Append', true}];
end

% Export the figure
exportgraphics(fig, filename, opts{:});
end